#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


# Pick the metrics you want the curve-trust to rely on (camera-only prior).
# These are directly tied to segmentation + detection stability.
DEFAULT_TRUST_METRICS = [
    "mask_iou_prev",
    "mask_flip_frac",
    "shore_std_ema",
    "water_edge_density",
    "det_boat",
    "boat_best_conf",
    "boat_track_iou_prev",
]


def safe_std(x: pd.Series, floor: float = 1e-9) -> float:
    v = float(np.nanstd(x.to_numpy(dtype=float), ddof=1))
    return max(v, floor)


def build_baseline_stats(base_df: pd.DataFrame, metric_cols: list) -> pd.DataFrame:
    rows = []
    for m in metric_cols:
        col = pd.to_numeric(base_df[m], errors="coerce")
        rows.append(
            {
                "metric": m,
                "baseline_mean": float(np.nanmean(col)),
                "baseline_std": safe_std(col),
                "p05": float(np.nanpercentile(col, 5)),
                "p50": float(np.nanpercentile(col, 50)),
                "p95": float(np.nanpercentile(col, 95)),
                "n": int(np.isfinite(col).sum()),
            }
        )
    return pd.DataFrame(rows)


def pct_change(mean_val: float, base_mean: float, eps: float = 1e-12) -> float:
    if not np.isfinite(mean_val) or not np.isfinite(base_mean):
        return np.nan
    if abs(base_mean) < eps:
        return np.nan
    return (mean_val / base_mean) - 1.0


def health_from_absz(abs_z: float, k: float = 2.0) -> float:
    # exp decay: abs_z=0 => 1, abs_z grows => 0
    if not np.isfinite(abs_z):
        return np.nan
    return float(np.exp(-abs_z / k))


def score_run(run_df: pd.DataFrame, baseline: pd.DataFrame, metric_cols: list, k: float) -> pd.DataFrame:
    b = baseline.set_index("metric")
    out_rows = []
    for m in metric_cols:
        if m not in run_df.columns:
            continue
        col = pd.to_numeric(run_df[m], errors="coerce")
        run_mean = float(np.nanmean(col))
        run_std = safe_std(col)

        base_mean = float(b.loc[m, "baseline_mean"])
        base_std = float(b.loc[m, "baseline_std"])

        z = (run_mean - base_mean) / base_std if np.isfinite(base_std) and base_std > 0 else np.nan
        absz = abs(z) if np.isfinite(z) else np.nan
        h = health_from_absz(absz, k=k)
        pc = pct_change(run_mean, base_mean)

        out_rows.append(
            {
                "metric": m,
                "run_mean": run_mean,
                "run_std": run_std,
                "baseline_mean": base_mean,
                "baseline_std": base_std,
                "z": z,
                "abs_z": absz,
                "pct_change": pc,
                "health": h,
                "n": int(np.isfinite(col).sum()),
            }
        )
    return pd.DataFrame(out_rows)


def compute_trust_curve(scored_metrics: pd.DataFrame, trust_metrics: list, weights: dict, strict: bool) -> float:
    g = scored_metrics.set_index("metric")

    present = [m for m in trust_metrics if m in g.index]
    if not present:
        return np.nan

    health_vals = np.array([float(g.loc[m, "health"]) for m in present], dtype=float)

    if strict:
        # strict mode: weakest link dominates
        return float(np.nanmin(health_vals))

    w = np.array([weights.get(m, 1.0) for m in present], dtype=float)
    w = w / w.sum()
    mask = np.isfinite(health_vals)
    if mask.sum() == 0:
        return np.nan
    ww = w[mask]
    ww = ww / ww.sum()
    return float(np.sum(ww * health_vals[mask]))


def _load_weights_yaml(path: str) -> dict:
    """Load metric_weights from a simple YAML file (no PyYAML dependency)."""
    weights = {}
    if not path or not os.path.isfile(path):
        return weights
    in_block = False
    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            if stripped == "metric_weights:" or stripped.startswith("metric_weights:"):
                in_block = True
                continue
            if in_block:
                if not line[0].isspace():
                    break
                parts = stripped.split(":", 1)
                if len(parts) == 2:
                    key = parts[0].strip()
                    try:
                        val = float(parts[1].strip())
                        weights[key] = val
                    except ValueError:
                        pass
    return weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined_csv", required=True, help="camera_all_runs.csv")
    ap.add_argument("--out_dir", required=True, help="camera outputs dir")
    ap.add_argument("--k", type=float, default=2.0, help="health decay factor for abs(z)")
    ap.add_argument("--strict", action="store_true", help="use min-health instead of weighted mean for trust")
    ap.add_argument("--trust_metrics", default=",".join(DEFAULT_TRUST_METRICS), help="comma list")
    ap.add_argument("--weights_yaml", default="", help="path to metric_weights.yaml (uniform if omitted)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.combined_csv)

    meta_cols = {"phenomenon", "level", "run_id", "source_path"}
    metric_cols = [c for c in df.columns if c not in meta_cols]

    # Baseline subset
    base = df[(df["phenomenon"] == "base") & (df["level"] == 0)]
    if len(base) == 0:
        raise RuntimeError("No baseline rows found for phenomenon=base, level=0")

    baseline_stats = build_baseline_stats(base, metric_cols)
    baseline_stats.to_csv(out_dir / "camera_baseline_stats.csv", index=False)

    trust_metrics = [m.strip() for m in args.trust_metrics.split(",") if m.strip()]

    yaml_weights = _load_weights_yaml(args.weights_yaml)
    if yaml_weights:
        weights = {m: yaml_weights.get(m, 1.0) for m in trust_metrics}
    else:
        weights = {m: 1.0 for m in trust_metrics}

    scored_rows = []
    trust_rows = []

    # Score each run_id separately (phenomenon + level)
    for run_id, run_df in df.groupby("run_id"):
        phen = str(run_df["phenomenon"].iloc[0])
        lvl = int(run_df["level"].iloc[0])

        scored = score_run(run_df, baseline_stats, metric_cols, k=args.k)
        scored.insert(0, "run_id", run_id)
        scored.insert(1, "phenomenon", phen)
        scored.insert(2, "level", lvl)
        scored_rows.append(scored)

        trust_val = compute_trust_curve(scored, trust_metrics, weights, strict=args.strict)
        trust_rows.append({"run_id": run_id, "phenomenon": phen, "level": lvl, "camera_trust_curve": trust_val})

    scored_all = pd.concat(scored_rows, ignore_index=True)
    scored_all.to_csv(out_dir / "camera_scored_by_run.csv", index=False)

    trust_df = pd.DataFrame(trust_rows).sort_values(["phenomenon", "level"])
    trust_df.to_csv(out_dir / "camera_trust_curve_by_run.csv", index=False)

    trust_lvl = trust_df.groupby(["phenomenon", "level"])["camera_trust_curve"].mean().reset_index()
    trust_lvl.to_csv(out_dir / "camera_trust_curve_by_level.csv", index=False)

    print("Wrote:")
    print(out_dir / "camera_baseline_stats.csv")
    print(out_dir / "camera_scored_by_run.csv")
    print(out_dir / "camera_trust_curve_by_run.csv")
    print(out_dir / "camera_trust_curve_by_level.csv")


if __name__ == "__main__":
    main()

