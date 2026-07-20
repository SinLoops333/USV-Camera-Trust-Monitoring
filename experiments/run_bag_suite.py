#!/usr/bin/env python3
"""
Unified experiment orchestrator for the camera trust pipeline.

Replaces the fragmented shell-script workflows (run_normal_suite.sh,
run_one_newbag_eval.sh, run_bag_metrics_logger.py) with a single
YAML-driven tool that produces structured, versioned experiment outputs.

Prerequisites:
    source ~/catkin_ws/devel/setup.bash

Examples:
    # List available suites
    ./run_bag_suite.py list

    # Dry-run to check bag availability
    ./run_bag_suite.py run smoke_test --dry-run

    # Run the nominal marine suite with a descriptive tag
    ./run_bag_suite.py run nominal_marine --tag baseline_v1

    # Override a launch arg for the run
    ./run_bag_suite.py run nominal_marine --overrides '{"learn_enabled": "true"}'

    # Run a single ad-hoc bag
    ./run_bag_suite.py bag ~/bags/usv/newbags_2021/dusk_barge.bag

    # Compare two experiment runs
    ./run_bag_suite.py compare 20260328_120000_baseline_v1 20260329_090000_conf_fusion

    # Produce a LaTeX-ready comparison table
    ./run_bag_suite.py compare <run_a> <run_b> --latex
"""

import argparse
import csv
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import time

try:
    import yaml
except ImportError:
    sys.exit("pyyaml is required: pip install pyyaml")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SUITES_YAML = os.path.join(SCRIPT_DIR, "bag_suites.yaml")
DEFAULT_EXPERIMENTS_DIR = os.path.join(SCRIPT_DIR, "experiments")

LAUNCH_PKG = "4WD_description"
LAUNCH_FILE = "camera_phase2_pipeline.launch"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _run_id(tag=None):
    ts = _ts()
    return f"{ts}_{tag}" if tag else ts


def _git_hash(short=True):
    try:
        cmd = ["git", "rev-parse"]
        if short:
            cmd.append("--short")
        cmd.append("HEAD")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5,
                           cwd=SCRIPT_DIR)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _expand(path):
    return os.path.expandvars(os.path.expanduser(path))


def _roslaunch_str(value):
    """Convert a Python value to a roslaunch-arg string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _kill_pg(proc):
    """Send SIGINT then SIGTERM to a process group."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=6)
    except (subprocess.TimeoutExpired, ProcessLookupError, OSError):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _roscore_alive():
    try:
        r = subprocess.run(["rostopic", "list"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Per-bag summary statistics
# ---------------------------------------------------------------------------

def _csv_stats(csv_path):
    """Parse the trust-node CSV and return summary statistics."""
    stats = {"csv_rows": 0}
    if not os.path.isfile(csv_path):
        return stats

    trust, alarm_lvls = [], []
    try:
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                stats["csv_rows"] += 1
                if "trust_final" in row:
                    try:
                        v = float(row["trust_final"])
                        if not math.isnan(v):
                            trust.append(v)
                    except (ValueError, TypeError):
                        pass
                if "alarm_level" in row:
                    try:
                        alarm_lvls.append(int(float(row["alarm_level"])))
                    except (ValueError, TypeError):
                        pass
    except Exception:
        return stats

    if trust:
        mu = sum(trust) / len(trust)
        var = sum((x - mu) ** 2 for x in trust) / len(trust)
        stats["trust_final_mean"] = round(mu, 4)
        stats["trust_final_std"] = round(var ** 0.5, 4)
        stats["trust_final_min"] = round(min(trust), 4)
        stats["trust_final_max"] = round(max(trust), 4)

    if alarm_lvls:
        n = len(alarm_lvls)
        stats["alarm_rate"] = round(sum(1 for a in alarm_lvls if a > 0) / n, 4)
        stats["alarm_transitions"] = sum(
            1 for i in range(1, n) if alarm_lvls[i] != alarm_lvls[i - 1]
        )

    return stats


# ---------------------------------------------------------------------------
# BagRun -- execute a single bag through the pipeline
# ---------------------------------------------------------------------------

class BagRun:
    def __init__(self, bag_path, label, category, run_dir,
                 launch_args, playback_rate, aux_topics,
                 timeout_sec=600, settle_sec=4.0, grace_sec=2.0):
        self.bag_path = _expand(bag_path)
        self.label = label
        self.category = category
        self.out_dir = os.path.join(run_dir, label)
        self.launch_args = launch_args
        self.playback_rate = playback_rate
        self.aux_topics = aux_topics or []
        self.timeout_sec = timeout_sec
        self.settle_sec = settle_sec
        self.grace_sec = grace_sec

        self.csv_path = os.path.join(self.out_dir, "live.csv")
        self.state_path = os.path.join(self.out_dir, "state.json")

        self._managed = []          # (Popen, file_handle|None)

    # -- process management -------------------------------------------------

    def _bg(self, cmd, stdout_path=None, log_name=None):
        """Start a background process, track it for cleanup."""
        fh = None
        stdout_target = subprocess.DEVNULL

        if stdout_path:
            fh = open(stdout_path, "w")
            stdout_target = fh
        elif log_name:
            log_path = os.path.join(self.out_dir, f"{log_name}.log")
            fh = open(log_path, "w")
            stdout_target = fh

        proc = subprocess.Popen(
            cmd,
            stdout=stdout_target,
            stderr=subprocess.STDOUT if not stdout_path else subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        self._managed.append((proc, fh))
        return proc

    def _cleanup(self):
        for proc, fh in reversed(self._managed):
            _kill_pg(proc)
            if fh:
                try:
                    fh.close()
                except Exception:
                    pass
        self._managed.clear()

    # -- main entry ---------------------------------------------------------

    def run(self):
        os.makedirs(self.out_dir, exist_ok=True)

        if not os.path.isfile(self.bag_path):
            res = self._result("skipped", reason=f"bag not found: {self.bag_path}")
            self._save(res)
            return res

        try:
            return self._execute()
        except KeyboardInterrupt:
            res = self._result("interrupted")
            self._save(res)
            raise
        except Exception as exc:
            res = self._result("error", error=str(exc))
            self._save(res)
            return res
        finally:
            self._cleanup()

    def _execute(self):
        # Auxiliary topic loggers
        for topic, stem in self.aux_topics:
            aux_csv = os.path.join(self.out_dir, f"aux_{stem}.csv")
            self._bg(["rostopic", "echo", "-p", topic], stdout_path=aux_csv)

        # Build roslaunch command
        args = dict(self.launch_args)
        args["out_csv"] = self.csv_path
        args["state_path"] = self.state_path
        args["level"] = self.label

        launch_cmd = ["roslaunch", LAUNCH_PKG, LAUNCH_FILE]
        for k, v in args.items():
            launch_cmd.append(f"{k}:={_roslaunch_str(v)}")

        self._bg(launch_cmd, log_name="roslaunch")

        time.sleep(self.settle_sec)

        # Play bag
        play_cmd = [
            "rosbag", "play",
            "-r", str(self.playback_rate),
            "--clock", "--quiet",
            self.bag_path,
        ]

        t0 = time.time()
        play = subprocess.Popen(
            play_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        while play.poll() is None:
            if (time.time() - t0) > self.timeout_sec:
                _kill_pg(play)
                wall = round(time.time() - t0, 1)
                stats = _csv_stats(self.csv_path)
                res = self._result("timeout", wall_sec=wall, **stats)
                self._save(res)
                return res
            time.sleep(0.5)

        play_rc = play.returncode
        time.sleep(self.grace_sec)

        wall = round(time.time() - t0, 1)
        stats = _csv_stats(self.csv_path)
        res = self._result("ok", wall_sec=wall, rosbag_rc=play_rc, **stats)
        self._save(res)
        return res

    # -- helpers ------------------------------------------------------------

    def _result(self, status, **extra):
        d = {
            "bag": os.path.basename(self.bag_path),
            "label": self.label,
            "category": self.category,
            "status": status,
        }
        d.update(extra)
        return d

    def _save(self, result):
        try:
            path = os.path.join(self.out_dir, "summary.json")
            with open(path, "w") as fh:
                json.dump(result, fh, indent=2, default=str)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# SuiteRunner -- orchestrate a full suite
# ---------------------------------------------------------------------------

class SuiteRunner:
    def __init__(self, suites_yaml, experiments_dir, tag=None):
        with open(suites_yaml) as fh:
            self.cfg = yaml.safe_load(fh)
        self.experiments_dir = _expand(experiments_dir)
        self.tag = tag
        self._defaults = self.cfg.get("defaults", {})
        self._aux = [
            tuple(e) for e in self.cfg.get("aux_topics", [])
        ]

    # -- list ---------------------------------------------------------------

    def list_suites(self):
        suites = self.cfg.get("suites", {})
        if not suites:
            print("No suites defined.")
            return
        print(f"{'Suite':30s}  {'Bags':>5s}  Description")
        print("-" * 72)
        for name, s in suites.items():
            n = len(s.get("bags", []))
            desc = s.get("description", "")
            print(f"{name:30s}  {n:5d}  {desc}")

    # -- run ----------------------------------------------------------------

    def run_suite(self, suite_name, overrides=None, dry_run=False):
        suites = self.cfg.get("suites", {})
        if suite_name not in suites:
            print(f"ERROR: unknown suite '{suite_name}'")
            print(f"Available: {', '.join(suites.keys())}")
            return None

        suite = suites[suite_name]
        bags = suite.get("bags", [])
        if not bags:
            print(f"ERROR: suite '{suite_name}' has no bags")
            return None

        run_id = _run_id(self.tag)
        run_dir = os.path.join(self.experiments_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        launch_args = self._build_args(suite, overrides)
        rate = suite.get("playback_rate",
                         self._defaults.get("playback_rate", 3.0))
        timeout = suite.get("timeout_sec",
                            self._defaults.get("timeout_sec", 600))
        settle = self._defaults.get("pre_play_settle_sec", 4.0)
        grace = self._defaults.get("post_play_grace_sec", 2.0)

        metadata = {
            "run_id": run_id,
            "suite": suite_name,
            "description": suite.get("description", ""),
            "timestamp": datetime.datetime.now().isoformat(),
            "git_hash": _git_hash(),
            "playback_rate": rate,
            "launch_args": {k: _roslaunch_str(v) for k, v in launch_args.items()},
            "overrides": overrides or {},
            "bag_labels": [b["label"] for b in bags],
        }
        with open(os.path.join(run_dir, "metadata.json"), "w") as fh:
            json.dump(metadata, fh, indent=2)

        if dry_run:
            return self._dry_run(suite_name, bags, run_dir, launch_args, rate)

        roscore_proc = self._ensure_roscore()

        print(f"\nSuite : {suite_name}")
        print(f"Run ID: {run_id}")
        print(f"Output: {run_dir}")
        print(f"Bags  : {len(bags)}  |  Rate: {rate}x  |  Timeout: {timeout}s")
        print("=" * 64)

        results = []
        try:
            for i, bdef in enumerate(bags, 1):
                label = bdef["label"]
                print(f"\n[{i}/{len(bags)}] {label}")
                print("-" * 44)

                runner = BagRun(
                    bag_path=bdef["path"],
                    label=label,
                    category=bdef.get("category", "unknown"),
                    run_dir=run_dir,
                    launch_args=launch_args,
                    playback_rate=rate,
                    aux_topics=self._aux,
                    timeout_sec=timeout,
                    settle_sec=settle,
                    grace_sec=grace,
                )
                res = runner.run()
                results.append(res)

                self._print_bag_result(res)
                time.sleep(1)

        except KeyboardInterrupt:
            print("\n\nInterrupted -- saving partial results.")

        finally:
            if roscore_proc is not None:
                _kill_pg(roscore_proc)

        self._write_suite_summary(run_dir, suite_name, results)
        self._write_combined_csv(run_dir, results)

        ok = sum(1 for r in results if r.get("status") == "ok")
        print(f"\n{'=' * 64}")
        print(f"Suite complete: {ok}/{len(bags)} OK")
        print(f"Results: {run_dir}")
        return run_id

    # -- single bag ---------------------------------------------------------

    def run_single_bag(self, bag_path, rate=3.0, overrides=None):
        stem = os.path.splitext(os.path.basename(bag_path))[0]
        self.cfg.setdefault("suites", {})["_adhoc"] = {
            "description": f"Ad-hoc: {stem}",
            "playback_rate": rate,
            "bags": [{"path": bag_path, "label": stem, "category": "adhoc"}],
        }
        return self.run_suite("_adhoc", overrides=overrides)

    # -- compare ------------------------------------------------------------

    @staticmethod
    def compare(dir_a, dir_b, latex=False, out_file=None):
        """Compare two experiment runs side-by-side."""
        def _load(d):
            p = os.path.join(d, "suite_summary.json")
            with open(p) as fh:
                return json.load(fh)

        sa, sb = _load(dir_a), _load(dir_b)
        id_a = os.path.basename(dir_a)
        id_b = os.path.basename(dir_b)

        by_label_a = {r["label"]: r for r in sa.get("bags", [])
                      if r.get("status") == "ok"}
        by_label_b = {r["label"]: r for r in sb.get("bags", [])
                      if r.get("status") == "ok"}
        common = sorted(set(by_label_a) & set(by_label_b))

        if not common:
            print("No common bags between the two runs.")
            return

        metrics = [
            ("trust_final_mean", "Trust Mean", ".4f"),
            ("trust_final_std",  "Trust Std",  ".4f"),
            ("alarm_rate",       "Alarm Rate", ".4f"),
            ("alarm_transitions", "Alarm Tr.", "d"),
        ]

        lines = []

        if latex:
            lines.append(_latex_table(common, by_label_a, by_label_b,
                                      metrics, id_a, id_b))
        else:
            lines.append(f"Comparison: {id_a}  vs  {id_b}")
            lines.append(f"Common bags: {len(common)}\n")

            hdr = f"{'Bag':26s}"
            for _, name, _ in metrics:
                hdr += f"  {name + ' A':>12s}  {name + ' B':>12s}  {'Delta':>9s}"
            lines.append(hdr)
            lines.append("-" * len(hdr))

            for label in common:
                ra, rb = by_label_a[label], by_label_b[label]
                row = f"{label:26s}"
                for key, _, fmt in metrics:
                    va, vb = ra.get(key), rb.get(key)
                    if va is not None and vb is not None:
                        delta = vb - va
                        row += f"  {va:>12{fmt}}  {vb:>12{fmt}}  {delta:>+9{fmt}}"
                    else:
                        row += f"  {'--':>12s}  {'--':>12s}  {'--':>9s}"
                lines.append(row)

            # Aggregate
            lines.append("-" * len(hdr))
            agg = f"{'AGGREGATE':26s}"
            for key, _, fmt in metrics:
                vals_a = [by_label_a[l].get(key) for l in common]
                vals_b = [by_label_b[l].get(key) for l in common]
                vals_a = [v for v in vals_a if v is not None]
                vals_b = [v for v in vals_b if v is not None]
                if vals_a and vals_b:
                    ma = sum(vals_a) / len(vals_a)
                    mb = sum(vals_b) / len(vals_b)
                    afmt = ".1f" if fmt == "d" else fmt
                    agg += f"  {ma:>12{afmt}}  {mb:>12{afmt}}  {mb - ma:>+9{afmt}}"
                else:
                    agg += f"  {'--':>12s}  {'--':>12s}  {'--':>9s}"
            lines.append(agg)

        text = "\n".join(lines)
        print(text)

        if out_file:
            with open(out_file, "w") as fh:
                fh.write(text + "\n")
            print(f"\nSaved to {out_file}")

    # -- internals ----------------------------------------------------------

    def _build_args(self, suite, overrides):
        args = dict(self._defaults.get("launch_args", {}))
        args.update(suite.get("launch_args", {}))
        if overrides:
            args.update(overrides)
        return args

    def _ensure_roscore(self):
        if _roscore_alive():
            return None
        print("Starting roscore ...")
        proc = subprocess.Popen(
            ["roscore"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        time.sleep(2)
        subprocess.run(["rosparam", "set", "use_sim_time", "true"],
                       capture_output=True, timeout=5)
        return proc

    def _dry_run(self, suite_name, bags, run_dir, launch_args, rate):
        run_id = os.path.basename(run_dir)
        print(f"\n=== DRY RUN: {suite_name} ===")
        print(f"Run ID      : {run_id}")
        print(f"Run dir     : {run_dir}")
        print(f"Playback    : {rate}x")
        print(f"Launch args : {json.dumps({k: _roslaunch_str(v) for k, v in launch_args.items()}, indent=2)}")
        print(f"\nBags ({len(bags)}):")
        for b in bags:
            p = _expand(b["path"])
            ok = os.path.isfile(p)
            tag = "OK" if ok else "MISSING"
            print(f"  [{tag:>7s}]  {b['label']:30s}  {p}")
        return run_id

    @staticmethod
    def _print_bag_result(res):
        status = res.get("status", "?")
        trust = res.get("trust_final_mean", "--")
        alarm = res.get("alarm_rate", "--")
        rows = res.get("csv_rows", 0)
        wall = res.get("wall_sec", "--")
        if isinstance(trust, float):
            trust = f"{trust:.4f}"
        if isinstance(alarm, float):
            alarm = f"{alarm:.4f}"
        print(f"  status={status}  rows={rows}  "
              f"trust_mean={trust}  alarm_rate={alarm}  wall={wall}s")

    @staticmethod
    def _write_suite_summary(run_dir, suite_name, results):
        ok = [r for r in results if r.get("status") == "ok"]
        summary = {
            "suite": suite_name,
            "total_bags": len(results),
            "ok": len(ok),
            "skipped": sum(1 for r in results if r.get("status") == "skipped"),
            "errors": sum(1 for r in results if r.get("status") == "error"),
            "timeouts": sum(1 for r in results if r.get("status") == "timeout"),
            "bags": results,
        }

        if ok:
            vals = [r["trust_final_mean"] for r in ok if "trust_final_mean" in r]
            if vals:
                summary["agg_trust_mean"] = round(sum(vals) / len(vals), 4)
            arates = [r["alarm_rate"] for r in ok if "alarm_rate" in r]
            if arates:
                summary["agg_alarm_rate"] = round(sum(arates) / len(arates), 4)

        with open(os.path.join(run_dir, "suite_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2, default=str)

    @staticmethod
    def _write_combined_csv(run_dir, results):
        cols = [
            "label", "category", "status", "wall_sec",
            "csv_rows", "trust_final_mean", "trust_final_std",
            "trust_final_min", "trust_final_max",
            "alarm_rate", "alarm_transitions",
        ]
        path = os.path.join(run_dir, "combined_summary.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in results:
                w.writerow(r)


# ---------------------------------------------------------------------------
# LaTeX helper
# ---------------------------------------------------------------------------

def _latex_table(common, by_a, by_b, metrics, id_a, id_b):
    ncols = 1 + len(metrics) * 3
    lines = [
        "% Auto-generated by run_bag_suite.py compare --latex",
        f"% A = {id_a}",
        f"% B = {id_b}",
        "\\begin{tabular}{l" + "rrr" * len(metrics) + "}",
        "\\toprule",
    ]
    sub = " & ".join([""] + [
        f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, name, _ in metrics
    ]) + " \\\\"
    lines.append(sub)

    col_hdrs = ["Bag"]
    for _ in metrics:
        col_hdrs += ["A", "B", "$\\Delta$"]
    lines.append(" & ".join(col_hdrs) + " \\\\")
    lines.append("\\midrule")

    for label in common:
        ra, rb = by_a[label], by_b[label]
        parts = [label.replace("_", "\\_")]
        for key, _, fmt in metrics:
            va, vb = ra.get(key), rb.get(key)
            if va is not None and vb is not None:
                delta = vb - va
                parts += [f"{va:{fmt}}", f"{vb:{fmt}}", f"{delta:+{fmt}}"]
            else:
                parts += ["--", "--", "--"]
        lines.append(" & ".join(parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        description="Camera trust pipeline experiment orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="cmd")

    # list
    ls = sub.add_parser("list", help="List available suites")
    ls.add_argument("--suites-yaml", default=DEFAULT_SUITES_YAML,
                    help="Path to bag_suites.yaml")

    # run
    rn = sub.add_parser("run", help="Run a bag suite")
    rn.add_argument("suite", help="Suite name from bag_suites.yaml")
    rn.add_argument("--tag", help="Optional tag appended to the run ID")
    rn.add_argument("--suites-yaml", default=DEFAULT_SUITES_YAML)
    rn.add_argument("--experiments-dir", default=DEFAULT_EXPERIMENTS_DIR)
    rn.add_argument("--overrides", type=json.loads, default=None, metavar="JSON",
                    help='Launch arg overrides as JSON, e.g. \'{"learn_enabled":"true"}\'')
    rn.add_argument("--dry-run", action="store_true",
                    help="Show what would run without executing")

    # bag (single)
    bg = sub.add_parser("bag", help="Run a single ad-hoc bag")
    bg.add_argument("bag_path", help="Path to a .bag file")
    bg.add_argument("--tag", default=None)
    bg.add_argument("--rate", type=float, default=3.0)
    bg.add_argument("--suites-yaml", default=DEFAULT_SUITES_YAML)
    bg.add_argument("--experiments-dir", default=DEFAULT_EXPERIMENTS_DIR)
    bg.add_argument("--overrides", type=json.loads, default=None, metavar="JSON")

    # compare
    cm = sub.add_parser("compare", help="Compare two experiment runs")
    cm.add_argument("run_a", help="Run ID or path to run directory")
    cm.add_argument("run_b", help="Run ID or path to run directory")
    cm.add_argument("--experiments-dir", default=DEFAULT_EXPERIMENTS_DIR)
    cm.add_argument("--latex", action="store_true",
                    help="Output a LaTeX booktabs table")
    cm.add_argument("-o", "--output", default=None,
                    help="Save comparison to file")

    return p


def _resolve_run_dir(identifier, experiments_dir):
    """Accept either an absolute path or a run-ID relative to experiments."""
    if os.path.isdir(identifier):
        return identifier
    candidate = os.path.join(_expand(experiments_dir), identifier)
    if os.path.isdir(candidate):
        return candidate
    sys.exit(f"Cannot find run directory: {identifier}")


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.cmd == "list":
        SuiteRunner(args.suites_yaml, ".").list_suites()

    elif args.cmd == "run":
        sr = SuiteRunner(args.suites_yaml, args.experiments_dir, tag=args.tag)
        run_id = sr.run_suite(args.suite, overrides=args.overrides,
                              dry_run=args.dry_run)
        if run_id:
            print(f"\nRun ID: {run_id}")

    elif args.cmd == "bag":
        sr = SuiteRunner(args.suites_yaml, args.experiments_dir, tag=args.tag)
        run_id = sr.run_single_bag(args.bag_path, rate=args.rate,
                                   overrides=args.overrides)
        if run_id:
            print(f"\nRun ID: {run_id}")

    elif args.cmd == "compare":
        da = _resolve_run_dir(args.run_a, args.experiments_dir)
        db = _resolve_run_dir(args.run_b, args.experiments_dir)
        SuiteRunner.compare(da, db, latex=args.latex, out_file=args.output)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
