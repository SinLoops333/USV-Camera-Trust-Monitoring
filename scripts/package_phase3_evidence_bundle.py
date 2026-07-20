#!/usr/bin/env python3
"""
Post-process a Phase 3 bag-eval run directory into a full evidence bundle:
  summaries/aggregate_summary.json (v2: dual-threshold reporting), plots/ (incl. dual-threshold chart),
  overlays/README.txt, aligned_samples/, env/versions.txt

Expects:
  RUN_DIR/run_manifest.json
  RUN_DIR/raw/events.jsonl
  RUN_DIR/raw/per_bag_summary.json (from summarize_phase3_bag_eval.py; v2 dual-threshold fields)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_events(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_aggregate_summary(
    run_dir: Path,
    manifest: Dict[str, Any],
    per_bag_path: Path,
    events: List[Dict[str, Any]],
) -> None:
    per_bag_doc = _load_json(per_bag_path)
    bags_meta = per_bag_doc.get("bags") or {}
    bag_order = sorted(bags_meta.keys())
    tau_char = None
    for bid in bag_order:
        v = bags_meta[bid].get("characterization_threshold")
        if v is not None:
            tau_char = float(v)
            break
    if tau_char is None:
        tau_char = 0.5

    dual_meta = per_bag_doc.get("dual_threshold_reporting") or {}
    n_packaged_total = sum(int(bags_meta[b].get("packaged_n_reliable") or 0) for b in bag_order)
    n_char_total = sum(int(bags_meta[b].get("characterization_n_reliable") or 0) for b in bag_order)
    n_events_total = len(events)

    doc = {
        "schema_version": "phase3_aggregate_summary_v2",
        "run_manifest_ref": "run_manifest.json",
        "total_events": n_events_total,
        "n_bags": len(bag_order),
        "bag_ids": bag_order,
        "dual_threshold_reporting": {
            "packaged_threshold_role": dual_meta.get(
                "packaged_threshold_role",
                "actual runtime decision policy (matches events.reliable)",
            ),
            "characterization_threshold": tau_char,
            "characterization_role": dual_meta.get(
                "characterization_role",
                "analysis/reporting only; not used by live reliability node",
            ),
        },
        "aggregate": {
            "n_scored_events": n_events_total,
            "packaged_n_reliable": n_packaged_total,
            "packaged_fraction_reliable": (n_packaged_total / n_events_total) if n_events_total else None,
            "characterization_threshold": tau_char,
            "characterization_n_reliable": n_char_total,
            "characterization_fraction_reliable": (n_char_total / n_events_total) if n_events_total else None,
        },
        "comparison": {
            bid: {
                "n_scored_events": bags_meta[bid].get("n_scored_events"),
                "mean_prob_reliable": bags_meta[bid].get("mean_prob_reliable"),
                "median_prob_reliable": bags_meta[bid].get("median_prob_reliable"),
                "mean_event_interval_wall_s": bags_meta[bid].get("mean_event_interval_wall_s"),
                "fraction_reliable": bags_meta[bid].get("fraction_reliable"),
                "packaged_threshold": bags_meta[bid].get("packaged_threshold"),
                "packaged_n_reliable": bags_meta[bid].get("packaged_n_reliable"),
                "packaged_fraction_reliable": bags_meta[bid].get("packaged_fraction_reliable"),
                "characterization_threshold": bags_meta[bid].get("characterization_threshold", tau_char),
                "characterization_n_reliable": bags_meta[bid].get("characterization_n_reliable"),
                "characterization_fraction_reliable": bags_meta[bid].get("characterization_fraction_reliable"),
            }
            for bid in bag_order
        },
        "operating_point": {
            "run_id": manifest.get("operating_point", {}).get("run_id"),
            "decision_threshold": manifest.get("operating_point", {}).get("decision_threshold"),
        },
    }
    out = run_dir / "summaries" / "aggregate_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def plot_per_bag(run_dir: Path, bag_id: str, evs: List[Dict[str, Any]]) -> None:
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    probs = [float(e["prob_reliable"]) for e in evs if "prob_reliable" in e]
    times = [float(e["wall_time_unix"]) for e in evs if "wall_time_unix" in e]
    dt = [times[i] - times[i - 1] for i in range(1, len(times))]

    x = list(range(1, len(probs) + 1))
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(x, probs, "b.-", linewidth=1)
    ax.set_xlabel("event index")
    ax.set_ylabel("prob_reliable")
    ax.set_title(f"{bag_id}: prob vs event index")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / f"per_bag_prob_timeseries_{bag_id}.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(probs, bins=min(20, max(5, len(probs))), color="steelblue", edgecolor="white")
    ax.set_xlabel("prob_reliable")
    ax.set_ylabel("count")
    ax.set_title(f"{bag_id}: prob histogram")
    fig.tight_layout()
    fig.savefig(plot_dir / f"per_bag_prob_hist_{bag_id}.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    if dt:
        ax.hist(dt, bins=min(20, max(5, len(dt))), color="coral", edgecolor="white")
        ax.set_xlabel("wall interval (s)")
        ax.set_ylabel("count")
        ax.set_title(f"{bag_id}: event interval histogram")
    else:
        ax.text(0.5, 0.5, "no intervals (n<2)", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(plot_dir / f"per_bag_event_interval_{bag_id}.png", dpi=120)
    plt.close(fig)


def plot_aggregate(run_dir: Path, per_bag_doc: Dict[str, Any]) -> None:
    plot_dir = run_dir / "plots"
    bags = per_bag_doc.get("bags") or {}
    bag_ids = sorted(bags.keys())
    if not bag_ids:
        return
    means = [bags[b].get("mean_prob_reliable") or 0.0 for b in bag_ids]
    fracs = [bags[b].get("fraction_reliable") or 0.0 for b in bag_ids]
    ns = [int(bags[b].get("n_scored_events") or 0) for b in bag_ids]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.arange(len(bag_ids))
    w = 0.6
    axes[0].bar(x, means, width=w, color="steelblue")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bag_ids, rotation=30, ha="right")
    axes[0].set_ylabel("mean prob_reliable")
    axes[0].set_title("Mean prob by bag")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, fracs, width=w, color="seagreen")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bag_ids, rotation=30, ha="right")
    axes[1].set_ylabel("fraction reliable")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Fraction reliable (packaged τ, runtime)")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, ns, width=w, color="darkorange")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(bag_ids, rotation=30, ha="right")
    axes[2].set_ylabel("n scored events")
    axes[2].set_title("Event count by bag")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Aggregate bag comparison (single run)")
    fig.tight_layout()
    fig.savefig(plot_dir / "aggregate_bag_comparison.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, fracs, width=w, color="seagreen")
    ax.set_xticks(x)
    ax.set_xticklabels(bag_ids, rotation=30, ha="right")
    ax.set_ylabel("fraction reliable")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fraction reliable (packaged τ, runtime)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "aggregate_fraction_reliable.png", dpi=120)
    plt.close(fig)


def plot_dual_threshold_comparison(run_dir: Path, per_bag_doc: Dict[str, Any]) -> None:
    """Side-by-side packaged vs characterization fraction reliable (reporting only for τ_char)."""
    plot_dir = run_dir / "plots"
    bags = per_bag_doc.get("bags") or {}
    bag_ids = sorted(bags.keys())
    if not bag_ids:
        return
    tau_char = 0.5
    for b in bag_ids:
        v = bags[b].get("characterization_threshold")
        if v is not None:
            tau_char = float(v)
            break
    fp = [float(bags[b].get("packaged_fraction_reliable") or 0.0) for b in bag_ids]
    fc = [float(bags[b].get("characterization_fraction_reliable") or 0.0) for b in bag_ids]
    x = np.arange(len(bag_ids))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w / 2, fp, width=w, label="packaged τ (runtime)", color="seagreen")
    ax.bar(x + w / 2, fc, width=w, label=f"characterization τ={tau_char:.2f} (reporting)", color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(bag_ids, rotation=30, ha="right")
    ax.set_ylabel("fraction reliable")
    ax.set_ylim(0, 1.05)
    ax.set_title("Dual-threshold comparison: runtime policy vs reporting-only τ")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "dual_threshold_fraction_by_bag.png", dpi=120)
    plt.close(fig)

    # Small aggregate table as JSON for inspectability
    n_tot = sum(int(bags[b].get("n_scored_events") or 0) for b in bag_ids)
    np_sum = sum(int(bags[b].get("packaged_n_reliable") or 0) for b in bag_ids)
    nc_sum = sum(int(bags[b].get("characterization_n_reliable") or 0) for b in bag_ids)
    tbl = {
        "n_scored_events": n_tot,
        "packaged_n_reliable": np_sum,
        "packaged_fraction_reliable": (np_sum / n_tot) if n_tot else None,
        "characterization_threshold": tau_char,
        "characterization_n_reliable": nc_sum,
        "characterization_fraction_reliable": (nc_sum / n_tot) if n_tot else None,
    }
    with open(plot_dir / "dual_threshold_aggregate_table.json", "w", encoding="utf-8") as f:
        json.dump(tbl, f, indent=2)
        f.write("\n")


def _try_cv2():
    try:
        import cv2

        return cv2
    except Exception:
        return None


def _try_bag_frame(bag_path: str, stamp_sec: float, topic: str) -> Optional[Any]:
    try:
        import rosbag
        from cv_bridge import CvBridge
    except Exception:
        return None
    bridge = CvBridge()
    best = None
    best_dt = 1e9
    try:
        with rosbag.Bag(bag_path, "r") as bag:
            for _, msg, t in bag.read_messages(topics=[topic]):
                if not hasattr(msg, "header") or not msg.header.stamp:
                    mt = t.to_sec()
                else:
                    mt = msg.header.stamp.to_sec()
                dt = abs(mt - stamp_sec)
                if dt < best_dt:
                    best_dt = dt
                    best = msg
    except Exception:
        return None
    if best is None or best_dt > 1.0:
        return None
    try:
        return bridge.compressed_imgmsg_to_cv2(best, desired_encoding="bgr8")
    except Exception:
        return None


def _load_mask(path: str, cv2: Any) -> Optional[Any]:
    if not path or not os.path.isfile(path):
        return None
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return m


def draw_evidence_panel(
    bgr: Optional[Any],
    mask: Optional[Any],
    bbox_xyxy: Sequence[float],
    prob: float,
    reliable: bool,
    bag_id: str,
    cv2: Any,
) -> Any:
    h = 0
    w = 0
    if bgr is not None:
        h, w = bgr.shape[:2]
    elif mask is not None:
        h, w = mask.shape[:2]
        bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    else:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = bgr.shape[:2]

    vis = bgr.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = f"p={prob:.3f} rel={reliable}"
    cv2.putText(vis, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(vis, bag_id, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    if mask is not None and bgr is not None:
        if mask.shape[:2] != bgr.shape[:2]:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        heat = np.zeros_like(bgr)
        heat[:, :, 0] = 0
        heat[:, :, 1] = mask
        heat[:, :, 2] = mask
        mask_vis = cv2.addWeighted(bgr, 0.65, heat, 0.35, 0)
        cv2.rectangle(mask_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(mask_vis, label + " (water tint)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return np.hstack([vis, mask_vis])
    return vis


def select_sample_indices(n: int) -> List[Tuple[str, int]]:
    """Indices into prob-sorted-ascending event list: two lowest, two highest, one median."""
    if n <= 0:
        return []
    picks: List[Tuple[str, int]] = []
    if n >= 1:
        picks.append(("low_01", 0))
    if n >= 2:
        picks.append(("low_02", 1))
    if n >= 1:
        picks.append(("high_01", n - 1))
    if n >= 3:
        picks.append(("high_02", n - 2))
    picks.append(("median", n // 2))
    seen: Set[int] = set()
    out: List[Tuple[str, int]] = []
    for lab, i in picks:
        i = max(0, min(n - 1, i))
        if i in seen:
            continue
        seen.add(i)
        out.append((lab, i))
    return out


def extract_visuals(
    run_dir: Path,
    manifest: Dict[str, Any],
    by_bag_events: Dict[str, List[Dict[str, Any]]],
) -> None:
    cv2 = _try_cv2()
    if cv2 is None:
        (run_dir / "overlays" / "notes.txt").parent.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "overlays" / "notes.txt", "w", encoding="utf-8") as f:
            f.write("OpenCV not available; skipped overlay generation.\n")
        return

    bag_paths = {b["bag_id"]: b["path"] for b in manifest.get("bags", []) if "bag_id" in b and "path" in b}
    topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))

    for bag_id, evs in sorted(by_bag_events.items()):
        if not evs:
            continue
        sorted_evs = sorted(evs, key=lambda e: float(e.get("prob_reliable", 0.0)))
        n = len(sorted_evs)
        samples = select_sample_indices(n)
        odir = run_dir / "overlays" / bag_id
        jdir = run_dir / "aligned_samples" / bag_id
        odir.mkdir(parents=True, exist_ok=True)
        jdir.mkdir(parents=True, exist_ok=True)

        bag_path = bag_paths.get(bag_id, "")

        for label, idx in samples:
            ev = sorted_evs[idx]
            ap = str(ev.get("aligned_path", ""))
            if not ap or not os.path.isfile(ap):
                continue
            try:
                with open(ap, "r", encoding="utf-8") as f:
                    ad = json.load(f)
            except Exception:
                continue
            bbox = (ad.get("bbox") or {}).get("xyxy")
            if not bbox or len(bbox) != 4:
                continue
            ts = float((ad.get("context") or {}).get("timestamp_sec", 0.0))
            mask_path = str(((ad.get("context") or {}).get("mask") or {}).get("path") or "")
            prob = float(ev.get("prob_reliable", 0.0))
            rel = bool(ev.get("reliable", False))

            bgr = _try_bag_frame(bag_path, ts, topic) if bag_path else None
            mask = _load_mask(mask_path, cv2)
            panel = draw_evidence_panel(bgr, mask, bbox, prob, rel, bag_id, cv2)
            out_png = odir / f"sample_{label}.png"
            cv2.imwrite(str(out_png), panel)

            dst_json = jdir / f"sample_{label}.json"
            shutil.copy2(ap, dst_json)


def write_env_snapshot(run_dir: Path) -> None:
    env_dir = run_dir / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    try:
        lines.append(subprocess.check_output(["uname", "-a"], text=True).strip())
    except Exception:
        pass
    lines.append(f"python: {sys.version.split()[0]}")
    for mod in ("numpy", "matplotlib", "torch", "cv2"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            lines.append(f"{mod}: {ver}")
        except Exception as e:
            lines.append(f"{mod}: unavailable ({e})")
    try:
        lines.append(subprocess.check_output(["rosversion", "-d"], text=True).strip())
    except Exception:
        lines.append("rosversion: n/a")
    with open(env_dir / "versions.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_overlays_readme(run_dir: Path) -> None:
    p = run_dir / "overlays" / "README.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "Overlays in this bundle are selected scored-evidence panels (camera frame + bbox + "
        "context mask tint from the aligned record). They are not full raw detector/proposal-field "
        "visualizations.\n",
        encoding="utf-8",
    )


def organize_summaries(run_dir: Path) -> None:
    raw = run_dir / "raw"
    summ = run_dir / "summaries"
    summ.mkdir(parents=True, exist_ok=True)
    for name in ("per_bag_summary.json",):
        p = raw / name
        if p.is_file():
            shutil.copy2(p, summ / name)
    notes = summ / "notes.txt"
    with open(notes, "w", encoding="utf-8") as f:
        f.write(
            "per_bag_summary.json copied from raw/; aggregate_summary.json generated.\n"
            "Dual-threshold reporting: packaged τ = runtime policy; characterization τ = analysis only "
            "(see per_bag_summary / aggregate_summary schema v2).\n"
            "Overlays: selected scored-evidence panels, not full raw proposal fields (see overlays/README.txt).\n"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Package Phase 3 evidence bundle under RUN_DIR.")
    ap.add_argument("run_dir", type=Path, help="Run directory containing raw/ and run_manifest.json")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--skip-visuals", action="store_true")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        print("missing run_manifest.json", file=sys.stderr)
        sys.exit(1)
    manifest = _load_json(manifest_path)
    raw = run_dir / "raw"
    events_path = raw / "events.jsonl"
    per_bag_path = raw / "per_bag_summary.json"
    if not events_path.is_file():
        print("missing raw/events.jsonl", file=sys.stderr)
        sys.exit(1)
    if not per_bag_path.is_file():
        print("missing raw/per_bag_summary.json — run summarize on events first", file=sys.stderr)
        sys.exit(1)

    events = _load_events(events_path)
    by_bag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_bag[str(e.get("bag_id", "unknown"))].append(e)

    organize_summaries(run_dir)
    write_overlays_readme(run_dir)
    write_aggregate_summary(run_dir, manifest, per_bag_path, events)

    per_bag_doc = _load_json(per_bag_path)
    if not args.skip_plots:
        for bid, evs in sorted(by_bag.items()):
            if evs:
                plot_per_bag(run_dir, bid, evs)
        plot_aggregate(run_dir, per_bag_doc)
        plot_dual_threshold_comparison(run_dir, per_bag_doc)

    if not args.skip_visuals:
        extract_visuals(run_dir, manifest, dict(by_bag))

    write_env_snapshot(run_dir)
    print(f"[evidence_bundle] packaged -> {run_dir}")


if __name__ == "__main__":
    main()
