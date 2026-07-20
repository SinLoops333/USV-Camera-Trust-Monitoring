#!/usr/bin/env python3
"""
Stage 2 post-experiment analysis.

Reads experiment outputs from run_stage2.py and produces:
  - Regression baseline summary tables
  - Perturbation category breakdown
  - night_tanker false-alarm diagnosis  (Exp 2.3)
  - Ablation comparison tables          (Exp 2.4-2.6)
  - Per-profile threshold verification  (Exp 2.7)
  - LaTeX-ready tables for paper

Prerequisites:
    pip install pandas numpy

Usage:
    # Full analysis of all completed experiments
    ./analyze_stage2.py

    # Analyze only specific sections
    ./analyze_stage2.py --only regression ablation

    # Produce LaTeX tables
    ./analyze_stage2.py --latex

Output:
    experiments/stage2_analysis/  -- all tables, diagnostics, and LaTeX files
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit("pandas and numpy required: pip install pandas numpy")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(SCRIPT_DIR, "experiments")
MANIFEST_PATH = os.path.join(EXPERIMENTS_DIR, "stage2_manifest.json")
ANALYSIS_DIR = os.path.join(EXPERIMENTS_DIR, "stage2_analysis")

PROFILES_DIR = os.path.join(SCRIPT_DIR, "..", "outputs", "profiles")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_manifest() -> dict:
    if not os.path.isfile(MANIFEST_PATH):
        sys.exit(f"Manifest not found: {MANIFEST_PATH}\nRun run_stage2.py first.")
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def _run_dir(run_id: str) -> str:
    return os.path.join(EXPERIMENTS_DIR, run_id)


def _load_suite_summary(run_id: str) -> dict:
    p = os.path.join(_run_dir(run_id), "suite_summary.json")
    if not os.path.isfile(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _load_bag_csv(run_id: str, label: str) -> Optional[pd.DataFrame]:
    p = os.path.join(_run_dir(run_id), label, "live.csv")
    if not os.path.isfile(p):
        return None
    try:
        df = pd.read_csv(p)
        for col in ["trust_final", "trust_curve", "trust_ml", "trust_conf",
                     "bad_mean", "alarm_level", "raw_alarm_level"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception:
        return None


def _load_aux_csv(run_id: str, label: str, stem: str) -> Optional[pd.DataFrame]:
    p = os.path.join(_run_dir(run_id), label, f"aux_{stem}.csv")
    if not os.path.isfile(p):
        return None
    try:
        return pd.read_csv(p, comment="%")
    except Exception:
        return None


def _bag_trust_stats(df: pd.DataFrame) -> dict:
    """Compute per-bag trust/alarm statistics from the live CSV."""
    stats = {"n_frames": len(df)}
    if "trust_final" in df.columns:
        t = df["trust_final"].dropna()
        if len(t) > 0:
            stats["trust_mean"] = round(float(t.mean()), 4)
            stats["trust_std"] = round(float(t.std()), 4)
            stats["trust_min"] = round(float(t.min()), 4)
            stats["trust_max"] = round(float(t.max()), 4)
            stats["trust_q05"] = round(float(t.quantile(0.05)), 4)
            stats["trust_q95"] = round(float(t.quantile(0.95)), 4)
    if "alarm_level" in df.columns:
        a = df["alarm_level"].dropna()
        n = len(a)
        if n > 0:
            stats["alarm_rate"] = round(float((a > 0).sum()) / n, 4)
            stats["warn_rate"] = round(float((a >= 1).sum()) / n, 4)
            stats["alert_rate"] = round(float((a >= 2).sum()) / n, 4)
            stats["hard_rate"] = round(float((a >= 3).sum()) / n, 4)
            transitions = int((a.diff().fillna(0) != 0).sum())
            stats["alarm_transitions"] = transitions
    if "raw_alarm_level" in df.columns and "alarm_level" in df.columns:
        raw = df["raw_alarm_level"].dropna()
        pers = df["alarm_level"].dropna()
        n = min(len(raw), len(pers))
        if n > 0:
            raw_tr = int((raw.diff().fillna(0) != 0).sum())
            pers_tr = int((pers.diff().fillna(0) != 0).sum())
            stats["raw_transitions"] = raw_tr
            stats["persistence_reduction"] = round(1.0 - pers_tr / max(raw_tr, 1), 4)
    return stats


def _section_header(title: str) -> str:
    line = "=" * 72
    return f"\n{line}\n  {title}\n{line}"


# ---------------------------------------------------------------------------
# Analysis Sections
# ---------------------------------------------------------------------------

class Stage2Analyzer:
    def __init__(self, manifest: dict, latex: bool = False):
        self.manifest = manifest
        self.latex = latex
        os.makedirs(ANALYSIS_DIR, exist_ok=True)
        self.report_lines: List[str] = []

    def _p(self, line: str = ""):
        self.report_lines.append(line)
        print(line)

    def _save_report(self):
        path = os.path.join(ANALYSIS_DIR, "stage2_report.txt")
        with open(path, "w") as f:
            f.write("\n".join(self.report_lines) + "\n")
        print(f"\nReport saved to: {path}")

    # -- Regression (2.1) ---------------------------------------------------

    def analyze_regression(self):
        info = self.manifest.get("regression")
        if not info:
            self._p("  [SKIP] regression not in manifest")
            return

        self._p(_section_header("EXPERIMENT 2.1: POST-FIX REGRESSION BASELINE"))

        run_id = info["run_id"]
        summary = _load_suite_summary(run_id)
        bags = summary.get("bags", [])

        rows = []
        for b in bags:
            if b.get("status") != "ok":
                self._p(f"  {b['label']:30s}  STATUS={b.get('status')}")
                continue
            df = _load_bag_csv(run_id, b["label"])
            if df is None:
                continue
            stats = _bag_trust_stats(df)
            stats["label"] = b["label"]
            stats["category"] = b.get("category", "?")
            rows.append(stats)

        if not rows:
            self._p("  No valid bags found.")
            return

        tbl = pd.DataFrame(rows)
        tbl = tbl.sort_values("label")
        cols = ["label", "category", "n_frames", "trust_mean", "trust_std",
                "trust_min", "trust_q05", "alarm_rate", "hard_rate", "alarm_transitions"]
        cols = [c for c in cols if c in tbl.columns]
        tbl_out = tbl[cols]

        path = os.path.join(ANALYSIS_DIR, "regression_summary.csv")
        tbl_out.to_csv(path, index=False)
        self._p(f"\n  Saved: {path}")
        self._p(f"\n{tbl_out.to_string(index=False)}")

        # Category aggregates
        self._p("\n  Category aggregates:")
        for cat, grp in tbl.groupby("category"):
            n = len(grp)
            tm = grp["trust_mean"].mean() if "trust_mean" in grp else float("nan")
            ar = grp["alarm_rate"].mean() if "alarm_rate" in grp else float("nan")
            self._p(f"    {cat:20s}  bags={n}  trust_mean={tm:.4f}  alarm_rate={ar:.4f}")

        if self.latex:
            self._latex_regression_table(tbl_out)

    def _latex_regression_table(self, tbl: pd.DataFrame):
        lines = [
            "% Auto-generated by analyze_stage2.py",
            "\\begin{tabular}{llrrrrrr}",
            "\\toprule",
            "Bag & Category & Frames & Trust $\\mu$ & Trust $\\sigma$ & "
            "Trust$_{\\min}$ & Alarm & Hard \\\\",
            "\\midrule",
        ]
        for _, row in tbl.iterrows():
            label = str(row.get("label", "")).replace("_", "\\_")
            cat = str(row.get("category", "")).replace("_", "\\_")
            nf = int(row.get("n_frames", 0))
            tm = row.get("trust_mean", float("nan"))
            ts = row.get("trust_std", float("nan"))
            tmin = row.get("trust_min", float("nan"))
            ar = row.get("alarm_rate", float("nan"))
            hr = row.get("hard_rate", float("nan"))
            lines.append(
                f"{label} & {cat} & {nf} & {tm:.4f} & {ts:.4f} & "
                f"{tmin:.4f} & {ar:.4f} & {hr:.4f} \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}"]

        path = os.path.join(ANALYSIS_DIR, "regression_table.tex")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        self._p(f"\n  LaTeX table saved: {path}")

    # -- Perturbation (2.2) -------------------------------------------------

    def analyze_perturbation(self):
        self._p(_section_header("EXPERIMENT 2.2: PERTURBATION AND COMPOUND SWEEP"))

        all_rows = []
        for key in ("perturbation", "compound"):
            info = self.manifest.get(key)
            if not info:
                self._p(f"  [SKIP] {key} not in manifest")
                continue

            run_id = info["run_id"]
            summary = _load_suite_summary(run_id)
            for b in summary.get("bags", []):
                if b.get("status") != "ok":
                    continue
                df = _load_bag_csv(run_id, b["label"])
                if df is None:
                    continue
                stats = _bag_trust_stats(df)
                stats["label"] = b["label"]
                stats["category"] = b.get("category", "?")
                stats["source"] = key
                all_rows.append(stats)

        if not all_rows:
            self._p("  No valid bags found.")
            return

        tbl = pd.DataFrame(all_rows).sort_values(["category", "label"])
        cols = ["label", "category", "n_frames", "trust_mean", "trust_std",
                "trust_min", "alarm_rate", "hard_rate", "alarm_transitions"]
        cols = [c for c in cols if c in tbl.columns]
        tbl_out = tbl[cols]

        path = os.path.join(ANALYSIS_DIR, "perturbation_summary.csv")
        tbl_out.to_csv(path, index=False)
        self._p(f"\n  Saved: {path}")
        self._p(f"\n{tbl_out.to_string(index=False)}")

        self._p("\n  Category aggregates:")
        for cat, grp in tbl.groupby("category"):
            n = len(grp)
            tm = grp["trust_mean"].mean()
            ar = grp["alarm_rate"].mean()
            hr = grp.get("hard_rate", pd.Series([0])).mean()
            self._p(f"    {cat:20s}  bags={n}  trust_mean={tm:.4f}  "
                    f"alarm_rate={ar:.4f}  hard_rate={hr:.4f}")

        if self.latex:
            self._latex_perturbation_table(tbl)

    def _latex_perturbation_table(self, tbl: pd.DataFrame):
        lines = [
            "% Auto-generated by analyze_stage2.py",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            "Category & $N$ & Trust $\\mu$ & Trust $\\sigma$ & "
            "Alarm Rate & Hard Rate & Transitions \\\\",
            "\\midrule",
        ]
        for cat, grp in tbl.groupby("category"):
            n = len(grp)
            tm = grp["trust_mean"].mean()
            ts = grp["trust_std"].mean()
            ar = grp["alarm_rate"].mean()
            hr = grp.get("hard_rate", pd.Series([0])).mean()
            tr = grp.get("alarm_transitions", pd.Series([0])).mean()
            cat_s = str(cat).replace("_", "\\_")
            lines.append(
                f"{cat_s} & {n} & {tm:.4f} & {ts:.4f} & "
                f"{ar:.4f} & {hr:.4f} & {tr:.1f} \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}"]

        path = os.path.join(ANALYSIS_DIR, "perturbation_table.tex")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        self._p(f"\n  LaTeX table saved: {path}")

    # -- Night Tanker Diagnosis (2.3) ---------------------------------------

    def analyze_night_tanker(self):
        self._p(_section_header("EXPERIMENT 2.3: NIGHT_TANKER FALSE-ALARM INVESTIGATION"))

        info = self.manifest.get("regression")
        if not info:
            self._p("  [SKIP] regression not in manifest (need night_tanker data)")
            return

        run_id = info["run_id"]
        df = _load_bag_csv(run_id, "night_tanker")
        if df is None:
            self._p("  [SKIP] night_tanker CSV not found in regression run")
            return

        stats = _bag_trust_stats(df)
        self._p(f"\n  Overall stats:")
        for k, v in sorted(stats.items()):
            self._p(f"    {k:30s} = {v}")

        # Identify alarm frames
        if "alarm_level" in df.columns and "trust_final" in df.columns:
            alarm_frames = df[df["alarm_level"] > 0]
            hard_frames = df[df["alarm_level"] >= 3]

            self._p(f"\n  Total frames:       {len(df)}")
            self._p(f"  Alarm frames (>0):  {len(alarm_frames)} "
                    f"({100*len(alarm_frames)/max(len(df),1):.1f}%)")
            self._p(f"  Hard frames (>=3):  {len(hard_frames)} "
                    f"({100*len(hard_frames)/max(len(df),1):.1f}%)")

            if len(alarm_frames) > 0:
                self._p(f"\n  Trust during alarm frames:")
                at = alarm_frames["trust_final"]
                self._p(f"    mean={at.mean():.4f}  std={at.std():.4f}  "
                        f"min={at.min():.4f}  max={at.max():.4f}")

            # Identify the worst contiguous alarm segments
            if len(hard_frames) > 0:
                self._p(f"\n  Worst hard-alarm segments (contiguous runs):")
                hard_mask = (df["alarm_level"] >= 3).astype(int)
                segments = []
                start = None
                for i, v in enumerate(hard_mask):
                    if v == 1 and start is None:
                        start = i
                    elif v == 0 and start is not None:
                        segments.append((start, i - 1))
                        start = None
                if start is not None:
                    segments.append((start, len(hard_mask) - 1))

                segments.sort(key=lambda s: s[1] - s[0], reverse=True)
                for j, (s, e) in enumerate(segments[:5]):
                    length = e - s + 1
                    seg_trust = df.iloc[s:e+1]["trust_final"]
                    self._p(f"    Segment {j+1}: frames {s}-{e} (len={length})  "
                            f"trust_mean={seg_trust.mean():.4f}  trust_min={seg_trust.min():.4f}")

        # Examine which metrics drive bad_mean up during alarm frames
        if "bad_mean" in df.columns and len(alarm_frames) > 0:
            self._p(f"\n  bad_mean during alarm frames:")
            bm = alarm_frames["bad_mean"]
            self._p(f"    mean={bm.mean():.4f}  max={bm.max():.4f}")

        # Check curve_top_causes from aux CSV
        causes_df = _load_aux_csv(run_id, "night_tanker", "curve_top_causes")
        if causes_df is not None and len(causes_df) > 0:
            self._p(f"\n  Top curve causes (from aux CSV, {len(causes_df)} rows):")
            cause_col = [c for c in causes_df.columns if "data" in c.lower() or "field" in c.lower()]
            if cause_col:
                cause_counts = causes_df[cause_col[0]].value_counts().head(10)
                for cause, count in cause_counts.items():
                    self._p(f"    {cause}: {count}")

        # Check active profile during alarm frames
        profile_df = _load_aux_csv(run_id, "night_tanker", "active_profile")
        if profile_df is not None and len(profile_df) > 0:
            self._p(f"\n  Active profiles (from aux CSV):")
            prof_col = [c for c in profile_df.columns if "data" in c.lower() or "field" in c.lower()]
            if prof_col:
                for prof, count in profile_df[prof_col[0]].value_counts().items():
                    self._p(f"    {prof}: {count} frames")

        # Trust component analysis during alarm frames
        comp_cols = ["trust_curve", "trust_ml", "trust_conf", "beta_eff"]
        available = [c for c in comp_cols if c in df.columns]
        if available and len(alarm_frames) > 0:
            self._p(f"\n  Trust components during alarm frames vs all frames:")
            self._p(f"    {'Component':20s}  {'All mean':>10s}  {'Alarm mean':>10s}  {'Delta':>10s}")
            self._p(f"    {'-'*60}")
            for c in available:
                all_m = df[c].mean()
                alarm_m = alarm_frames[c].mean()
                delta = alarm_m - all_m
                self._p(f"    {c:20s}  {all_m:10.4f}  {alarm_m:10.4f}  {delta:+10.4f}")

        # Diagnosis conclusion
        self._p(f"\n  DIAGNOSIS:")
        if stats.get("hard_rate", 0) > 0.05:
            self._p(f"    night_tanker has {stats.get('hard_rate',0)*100:.1f}% hard-alarm rate.")
            self._p(f"    This exceeds the 0% target for nominal bags.")
            if stats.get("trust_min", 1.0) < 0.60:
                self._p(f"    trust_min={stats.get('trust_min',0):.4f} < 0.60 -> genuine trust drops.")
            self._p(f"    Possible causes: camera shake during tanker pass, low-light")
            self._p(f"    noise, or night profile thresholds too aggressive.")
            self._p(f"    ACTION: Review whether night_tanker should be reclassified")
            self._p(f"    as natural_stress, or if night profile thresholds need adjustment.")
        else:
            self._p(f"    night_tanker hard-alarm rate is acceptable "
                    f"({stats.get('hard_rate',0)*100:.1f}%).")

        # Save diagnostic CSV
        diag_path = os.path.join(ANALYSIS_DIR, "night_tanker_diagnosis.csv")
        df.to_csv(diag_path, index=False)
        self._p(f"\n  Full CSV saved: {diag_path}")

    # -- Ablations (2.4-2.6) ------------------------------------------------

    def analyze_ablations(self):
        self._p(_section_header("EXPERIMENTS 2.4-2.6: ABLATION STUDIES"))

        baseline_info = self.manifest.get("ablation_baseline")
        if not baseline_info:
            self._p("  [SKIP] ablation_baseline not in manifest")
            return

        ablations = [
            ("ablation_conf_fusion", "2.4: Confidence Fusion",
             "Fixed beta (no conf modulation)"),
            ("ablation_persistence", "2.5: Alarm Persistence",
             "Frame-wise alarms (no N-of-M)"),
            ("ablation_weights", "2.6: Metric Weights",
             "Uniform weights (all 1.0)"),
        ]

        baseline_stats = self._collect_ablation_stats(baseline_info["run_id"])
        if not baseline_stats:
            self._p("  No valid baseline bags.")
            return

        all_comparisons = []

        for abl_key, abl_title, abl_desc in ablations:
            abl_info = self.manifest.get(abl_key)
            if not abl_info:
                self._p(f"\n  [SKIP] {abl_key} not in manifest")
                continue

            self._p(f"\n  --- {abl_title}: {abl_desc} ---")

            abl_stats = self._collect_ablation_stats(abl_info["run_id"])
            if not abl_stats:
                self._p(f"  No valid bags for {abl_key}")
                continue

            common_labels = sorted(set(baseline_stats) & set(abl_stats))
            if not common_labels:
                self._p(f"  No common bags between baseline and {abl_key}")
                continue

            rows = []
            for label in common_labels:
                bs = baseline_stats[label]
                ab = abl_stats[label]
                row = {"label": label}
                for metric in ["trust_mean", "trust_std", "alarm_rate",
                               "hard_rate", "alarm_transitions"]:
                    bv = bs.get(metric, float("nan"))
                    av = ab.get(metric, float("nan"))
                    row[f"baseline_{metric}"] = bv
                    row[f"ablation_{metric}"] = av
                    if not (math.isnan(bv) or math.isnan(av)):
                        row[f"delta_{metric}"] = av - bv
                    else:
                        row[f"delta_{metric}"] = float("nan")
                rows.append(row)

            comp_df = pd.DataFrame(rows)
            path = os.path.join(ANALYSIS_DIR, f"ablation_{abl_key}.csv")
            comp_df.to_csv(path, index=False)
            self._p(f"  Saved: {path}")

            # Print summary
            self._p(f"\n  {'Bag':26s}  {'Trust A':>8s} {'Trust B':>8s} "
                    f"{'Delta':>8s}  {'Alarm A':>8s} {'Alarm B':>8s} {'Delta':>8s}")
            self._p(f"  {'-'*80}")

            for _, row in comp_df.iterrows():
                self._p(
                    f"  {row['label']:26s}  "
                    f"{row.get('baseline_trust_mean', float('nan')):8.4f} "
                    f"{row.get('ablation_trust_mean', float('nan')):8.4f} "
                    f"{row.get('delta_trust_mean', float('nan')):+8.4f}  "
                    f"{row.get('baseline_alarm_rate', float('nan')):8.4f} "
                    f"{row.get('ablation_alarm_rate', float('nan')):8.4f} "
                    f"{row.get('delta_alarm_rate', float('nan')):+8.4f}"
                )

            # Aggregate
            agg = {}
            for metric in ["trust_mean", "alarm_rate", "alarm_transitions"]:
                bcol = f"baseline_{metric}"
                acol = f"ablation_{metric}"
                dcol = f"delta_{metric}"
                if bcol in comp_df and acol in comp_df:
                    agg[f"baseline_{metric}"] = comp_df[bcol].mean()
                    agg[f"ablation_{metric}"] = comp_df[acol].mean()
                    agg[f"delta_{metric}"] = comp_df[dcol].mean()

            self._p(f"\n  AGGREGATE for {abl_title}:")
            self._p(f"    Trust mean:  baseline={agg.get('baseline_trust_mean',0):.4f}  "
                    f"ablation={agg.get('ablation_trust_mean',0):.4f}  "
                    f"delta={agg.get('delta_trust_mean',0):+.4f}")
            self._p(f"    Alarm rate:  baseline={agg.get('baseline_alarm_rate',0):.4f}  "
                    f"ablation={agg.get('ablation_alarm_rate',0):.4f}  "
                    f"delta={agg.get('delta_alarm_rate',0):+.4f}")

            # Persistence-specific: transition reduction ratio
            if abl_key == "ablation_persistence":
                self._p(f"\n  Alarm transition comparison (persistence effect):")
                for label in common_labels:
                    bs_tr = baseline_stats[label].get("alarm_transitions", 0)
                    ab_tr = abl_stats[label].get("alarm_transitions", 0)
                    reduction = 1.0 - bs_tr / max(ab_tr, 1)
                    self._p(f"    {label:26s}  baseline={bs_tr:4d}  "
                            f"no_persist={ab_tr:4d}  "
                            f"reduction={reduction:+.1%}")

            all_comparisons.append((abl_key, abl_title, comp_df))

        if self.latex and all_comparisons:
            self._latex_ablation_table(all_comparisons)

    def _collect_ablation_stats(self, run_id: str) -> Dict[str, dict]:
        summary = _load_suite_summary(run_id)
        result = {}
        for b in summary.get("bags", []):
            if b.get("status") != "ok":
                continue
            df = _load_bag_csv(run_id, b["label"])
            if df is None:
                continue
            result[b["label"]] = _bag_trust_stats(df)
        return result

    def _latex_ablation_table(self, comparisons):
        lines = [
            "% Auto-generated by analyze_stage2.py",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            "Ablation & Bag & Trust$_A$ & Trust$_B$ & $\\Delta$Trust & "
            "Alarm$_A$ & Alarm$_B$ \\\\",
            "\\midrule",
        ]
        for abl_key, abl_title, comp_df in comparisons:
            for i, row in comp_df.iterrows():
                label = str(row["label"]).replace("_", "\\_")
                abl_short = abl_title.split(":")[0].strip()
                lines.append(
                    f"{abl_short} & {label} & "
                    f"{row.get('baseline_trust_mean', float('nan')):.4f} & "
                    f"{row.get('ablation_trust_mean', float('nan')):.4f} & "
                    f"{row.get('delta_trust_mean', float('nan')):+.4f} & "
                    f"{row.get('baseline_alarm_rate', float('nan')):.4f} & "
                    f"{row.get('ablation_alarm_rate', float('nan')):.4f} \\\\"
                )
            lines.append("\\midrule")

        if lines[-1] == "\\midrule":
            lines[-1] = "\\bottomrule"
        lines.append("\\end{tabular}")

        path = os.path.join(ANALYSIS_DIR, "ablation_table.tex")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        self._p(f"\n  LaTeX ablation table saved: {path}")

    # -- Threshold Verification (2.7) ---------------------------------------

    def analyze_thresholds(self):
        self._p(_section_header("EXPERIMENT 2.7: PER-PROFILE THRESHOLD VERIFICATION"))

        info = self.manifest.get("regression")
        if not info:
            self._p("  [SKIP] regression not in manifest")
            return

        run_id = info["run_id"]
        summary = _load_suite_summary(run_id)
        nominal_bags = [b for b in summary.get("bags", [])
                        if b.get("category") == "nominal" and b.get("status") == "ok"]

        if not nominal_bags:
            self._p("  No nominal bags found in regression run.")
            return

        # Load all nominal CSVs and try to get profile info
        all_nominal = []
        for b in nominal_bags:
            df = _load_bag_csv(run_id, b["label"])
            if df is not None:
                df["bag_label"] = b["label"]
                all_nominal.append(df)

        if not all_nominal:
            self._p("  No valid nominal CSVs.")
            return

        combined = pd.concat(all_nominal, ignore_index=True)
        self._p(f"\n  Total nominal frames: {len(combined)}")

        # Global threshold analysis
        if "trust_final" in combined.columns:
            trust = combined["trust_final"].dropna()
            q05 = float(trust.quantile(0.05))
            q02 = float(trust.quantile(0.02))
            q01 = float(trust.quantile(0.01))
            self._p(f"\n  Global trust quantiles on nominal data:")
            self._p(f"    q01={q01:.4f}  q02={q02:.4f}  q05={q05:.4f}")
            self._p(f"    Current alarm_threshold=0.68")
            self._p(f"    Implied threshold (q05) would be {q05:.4f}")

        # Per-bag analysis
        self._p(f"\n  Per-bag trust distribution:")
        self._p(f"  {'Bag':26s}  {'mean':>8s} {'std':>8s} {'min':>8s} "
                f"{'q05':>8s} {'q95':>8s} {'alarm%':>8s}")
        self._p(f"  {'-'*78}")

        for b in nominal_bags:
            df = _load_bag_csv(run_id, b["label"])
            if df is None:
                continue
            t = df["trust_final"].dropna()
            ar = (df["alarm_level"].dropna() > 0).mean() if "alarm_level" in df else float("nan")
            self._p(
                f"  {b['label']:26s}  {t.mean():8.4f} {t.std():8.4f} {t.min():8.4f} "
                f"{t.quantile(0.05):8.4f} {t.quantile(0.95):8.4f} {ar*100:7.1f}%"
            )

        # Load current profile thresholds for comparison
        profiles_dir = os.path.normpath(PROFILES_DIR)
        if os.path.isdir(profiles_dir):
            self._p(f"\n  Current profile thresholds:")
            self._p(f"  {'Profile':20s}  {'warn':>8s} {'alert':>8s} {'hard':>8s} {'alarm':>8s}")
            self._p(f"  {'-'*62}")
            for fn in sorted(os.listdir(profiles_dir)):
                if not fn.endswith(".json"):
                    continue
                name = os.path.splitext(fn)[0]
                try:
                    with open(os.path.join(profiles_dir, fn)) as f:
                        d = json.load(f)
                    thr = d.get("alarm_thresholds", {})
                    if thr:
                        self._p(
                            f"  {name:20s}  "
                            f"{thr.get('warn_threshold', float('nan')):8.4f} "
                            f"{thr.get('alert_threshold', float('nan')):8.4f} "
                            f"{thr.get('hard_threshold', float('nan')):8.4f} "
                            f"{thr.get('alarm_threshold', float('nan')):8.4f}"
                        )
                    else:
                        self._p(f"  {name:20s}  [NO THRESHOLDS]")
                except Exception:
                    pass

            self._p(f"\n  Recommendation: Compare per-bag q05 with active profile's")
            self._p(f"  alarm_threshold. If q05 < threshold for any nominal bag,")
            self._p(f"  that profile's thresholds may be too aggressive.")

    # -- Adaptation Test (2.8) ----------------------------------------------

    def analyze_adaptation(self):
        self._p(_section_header("EXPERIMENT 2.8: ONLINE ADAPTATION TEST (OPTIONAL)"))

        info = self.manifest.get("adaptation")
        if not info:
            self._p("  [SKIP] adaptation not in manifest")
            return

        run_id = info["run_id"]
        summary = _load_suite_summary(run_id)
        bags = summary.get("bags", [])

        self._p(f"\n  Adaptation test with learn_enabled=true:")
        self._p(f"  {'Bag':26s}  {'frames':>8s} {'trust_mean':>10s} "
                f"{'learn_frac':>10s} {'alarm_rate':>10s}")
        self._p(f"  {'-'*70}")

        for b in bags:
            if b.get("status") != "ok":
                continue
            df = _load_bag_csv(run_id, b["label"])
            if df is None:
                continue
            stats = _bag_trust_stats(df)
            learn_frac = float("nan")
            if "learn_allowed" in df.columns:
                la = pd.to_numeric(df["learn_allowed"], errors="coerce").dropna()
                if len(la) > 0:
                    learn_frac = float(la.mean())

            self._p(
                f"  {b['label']:26s}  {stats.get('n_frames',0):8d} "
                f"{stats.get('trust_mean', float('nan')):10.4f} "
                f"{learn_frac:10.4f} "
                f"{stats.get('alarm_rate', float('nan')):10.4f}"
            )

        # Compare against regression baseline
        reg_info = self.manifest.get("regression")
        if reg_info:
            self._p(f"\n  Comparison with static baseline (regression run):")
            reg_stats = self._collect_ablation_stats(reg_info["run_id"])
            adp_stats = self._collect_ablation_stats(run_id)
            common = sorted(set(reg_stats) & set(adp_stats))
            for label in common:
                rs = reg_stats[label]
                ads = adp_stats[label]
                dt = ads.get("trust_mean", 0) - rs.get("trust_mean", 0)
                self._p(f"    {label:26s}  static={rs.get('trust_mean',0):.4f}  "
                        f"adaptive={ads.get('trust_mean',0):.4f}  delta={dt:+.4f}")

    # -- Run all -------------------------------------------------------------

    def run_all(self, only: Optional[List[str]] = None):
        sections = [
            ("regression", self.analyze_regression),
            ("perturbation", self.analyze_perturbation),
            ("night_tanker", self.analyze_night_tanker),
            ("ablation", self.analyze_ablations),
            ("threshold", self.analyze_thresholds),
            ("adaptation", self.analyze_adaptation),
        ]

        self._p("=" * 72)
        self._p("  STAGE 2 ANALYSIS REPORT")
        self._p("=" * 72)
        self._p(f"  Manifest: {MANIFEST_PATH}")
        self._p(f"  Available experiments: {', '.join(sorted(self.manifest.keys()))}")

        for name, fn in sections:
            if only and name not in only:
                continue
            try:
                fn()
            except Exception as exc:
                self._p(f"\n  ERROR in {name}: {exc}")

        self._save_report()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 post-experiment analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--only", nargs="+",
                        choices=["regression", "perturbation", "night_tanker",
                                 "ablation", "threshold", "adaptation"],
                        help="Analyze only specific sections")
    parser.add_argument("--latex", action="store_true",
                        help="Generate LaTeX tables")
    args = parser.parse_args()

    manifest = _load_manifest()
    analyzer = Stage2Analyzer(manifest, latex=args.latex)
    analyzer.run_all(only=args.only)


if __name__ == "__main__":
    main()
