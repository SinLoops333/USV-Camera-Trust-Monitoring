#!/usr/bin/env python3
"""
plot_ai_metrics_progression.py

Loads camera_ai_metrics_logger xlsx outputs for multiple tests (base, 20, 40, 60, 80, 100)
and plots:
  1) Per-metric time series across tests (relative time)
  2) Per-metric summary trends vs noise level (mean + std error bars)

Expected folder:
  <camera>/sunny  (auto-detected from script location)

Expected files (example):
  base.xlsx
  20.xlsx
  40.xlsx
  60.xlsx
  80.xlsx
  100.xlsx

Also supports names like:
  base_all.xlsx, test20.xlsx, etc. as long as the noise level can be parsed.

Assumes the workbook contains a sheet named "metrics".
If not, uses the first sheet.

Outputs:
  - PNG plots into: <folder>/plots/
  - Also shows figures on screen unless --no_show

Usage:
  python3 plot_sunny.py [--folder <path>]

Optional:
  --smooth_window 25
  --max_points 0          # 0 means no downsample
  --no_show
"""

import os
import re
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FOLDER = os.path.normpath(os.path.join(_HERE, os.pardir, "sunny"))


# -------------------------------
# Helpers
# -------------------------------

def parse_test_level_from_filename(fname: str) -> Optional[int]:
    """
    Returns noise level as int:
      base -> 0
      20, 40, 60, 80, 100 -> as parsed
    """
    base = os.path.splitext(os.path.basename(fname))[0].lower()

    if "base" in base:
        return 0

    # Find the first integer group
    m = re.search(r"(\d+)", base)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def load_metrics_xlsx(path: str) -> pd.DataFrame:
    """
    Loads metrics sheet from xlsx and returns a cleaned dataframe.
    """
    # Try metrics sheet first
    try:
        df = pd.read_excel(path, sheet_name="metrics", engine="openpyxl")
    except Exception:
        # Fallback: first sheet
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")

    # Normalize columns
    df.columns = [str(c).strip() for c in df.columns]

    # Must have ros_time or something close
    if "ros_time" not in df.columns:
        # sometimes might be "ros_time " etc
        for c in df.columns:
            if c.strip().lower() == "ros_time":
                df.rename(columns={c: "ros_time"}, inplace=True)
                break

    if "ros_time" not in df.columns:
        raise ValueError(f"'ros_time' column not found in {path}. Columns: {df.columns.tolist()}")

    # Drop fully empty rows
    df = df.dropna(how="all").copy()

    # Ensure numeric where possible
    for c in df.columns:
        if c == "ros_time":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["ros_time"] = pd.to_numeric(df["ros_time"], errors="coerce")
    df = df.dropna(subset=["ros_time"]).copy()

    # Sort by time
    df = df.sort_values("ros_time").reset_index(drop=True)

    # Add relative time
    t0 = float(df["ros_time"].iloc[0])
    df["t_rel_sec"] = df["ros_time"] - t0

    return df


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=max(2, window // 4), center=True).mean()


def maybe_downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """
    Downsample to at most max_points by stride.
    If max_points <= 0, do nothing.
    """
    if max_points is None or max_points <= 0:
        return df
    n = len(df)
    if n <= max_points:
        return df
    stride = int(np.ceil(n / max_points))
    return df.iloc[::stride].reset_index(drop=True)


def safe_metric_list(all_cols: List[str]) -> List[str]:
    """
    Choose metrics to plot, excluding bookkeeping and optional zeros-only columns if needed.
    """
    exclude = {
        "ros_time", "t_rel_sec",
        "img_w", "img_h",
    }
    metrics = [c for c in all_cols if c not in exclude]

    # Keep a sensible default order, grouped like your logger
    preferred = [
        # WaterSeg
        "water_frac", "nonwater_frac", "shore_y", "shore_valid", "shore_std_ema",
        "water_largest_cc_frac", "water_cc_count", "water_edge_density",
        "mask_iou_prev", "mask_flip_frac", "mask_ms",
        # YOLO
        "yolo_ms", "det_total", "det_boat",
        "boat_best_conf", "boat_best_area_frac",
        "boat_best_cx_norm", "boat_best_cy_norm", "boat_center_dist_norm",
        "boat_best_aspect", "boat_best_water_overlap", "boat_track_iou_prev",
        # frame dt
        "frame_dt_ms",
    ]
    out = [m for m in preferred if m in metrics]
    # add any extras at the end
    out += [m for m in metrics if m not in out]
    return out


def savefig(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight")


# -------------------------------
# Plotting
# -------------------------------

def plot_time_series_per_metric(
    runs: Dict[int, pd.DataFrame],
    metrics: List[str],
    out_dir: str,
    smooth_window: int,
    max_points: int,
):
    """
    One figure per metric showing all noise levels over relative time.
    """
    levels = sorted(runs.keys())

    for metric in metrics:
        plt.figure(figsize=(11, 6))

        for lvl in levels:
            df = maybe_downsample(runs[lvl], max_points)
            if metric not in df.columns:
                continue

            y = df[metric]
            x = df["t_rel_sec"]

            # Rolling mean for readability
            y_s = rolling_mean(y, smooth_window)

            label = "base" if lvl == 0 else str(lvl)
            plt.plot(x, y_s, label=label)

        plt.title(f"Time series: {metric} (rolling mean window={smooth_window})")
        plt.xlabel("t_rel_sec")
        plt.ylabel(metric)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3, fontsize=9)

        savefig(os.path.join(out_dir, "timeseries", f"timeseries_{metric}.png"))
        plt.close()


def plot_summary_vs_noise(
    runs: Dict[int, pd.DataFrame],
    metrics: List[str],
    out_dir: str,
):
    """
    For each metric: mean value vs noise level with std error bars.
    Also makes a combined multi-metric overview for key metrics.
    """
    levels = sorted(runs.keys())

    # Compute stats
    rows = []
    for lvl in levels:
        df = runs[lvl]
        for m in metrics:
            if m not in df.columns:
                continue
            s = df[m].dropna()
            if len(s) == 0:
                continue
            mean = float(s.mean())
            std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
            sem = std / float(np.sqrt(max(1, len(s))))
            rows.append({"level": lvl, "metric": m, "mean": mean, "std": std, "sem": sem, "n": len(s)})

    stats = pd.DataFrame(rows)
    if stats.empty:
        print("No stats computed. Check that your xlsx columns match expected metrics.")
        return

    # One figure per metric
    for m in metrics:
        sub = stats[stats["metric"] == m].sort_values("level")
        if sub.empty:
            continue

        x = sub["level"].values.astype(float)
        y = sub["mean"].values.astype(float)
        e = sub["sem"].values.astype(float)

        plt.figure(figsize=(9, 5))
        plt.errorbar(x, y, yerr=e, fmt="-o", capsize=4)
        plt.title(f"Noise progression: mean({m}) vs level")
        plt.xlabel("noise level (base=0)")
        plt.ylabel(f"mean {m}")
        plt.grid(True, alpha=0.3)

        savefig(os.path.join(out_dir, "summary_vs_noise", f"summary_{m}.png"))
        plt.close()

    # Combined overview for a few key metrics
    key_metrics = [
        "water_frac",
        "shore_std_ema",
        "mask_iou_prev",
        "mask_flip_frac",
        "mask_ms",
        "yolo_ms",
        "det_boat",
        "boat_best_conf",
        "boat_track_iou_prev",
        "boat_best_water_overlap",
    ]
    key_metrics = [m for m in key_metrics if m in stats["metric"].unique()]

    if key_metrics:
        plt.figure(figsize=(11, 7))
        for m in key_metrics:
            sub = stats[stats["metric"] == m].sort_values("level")
            x = sub["level"].values.astype(float)
            y = sub["mean"].values.astype(float)
            plt.plot(x, y, marker="o", label=m)

        plt.title("Noise progression overview (means)")
        plt.xlabel("noise level (base=0)")
        plt.ylabel("mean value (raw units)")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9)

        savefig(os.path.join(out_dir, "summary_vs_noise", "summary_overview_key_metrics.png"))
        plt.close()

    # Save stats CSV for quick inspection
    os.makedirs(out_dir, exist_ok=True)
    stats.to_csv(os.path.join(out_dir, "summary_stats.csv"), index=False)


def plot_distribution_boxplots(
    runs: Dict[int, pd.DataFrame],
    metrics: List[str],
    out_dir: str,
    max_points: int,
):
    """
    For each metric: boxplot distributions across noise levels.
    """
    levels = sorted(runs.keys())

    for m in metrics:
        data = []
        labels = []
        for lvl in levels:
            df = maybe_downsample(runs[lvl], max_points)
            if m not in df.columns:
                continue
            vals = df[m].dropna().values
            if len(vals) == 0:
                continue
            data.append(vals)
            labels.append("base" if lvl == 0 else str(lvl))

        if len(data) < 2:
            continue

        plt.figure(figsize=(11, 6))
        plt.boxplot(data, labels=labels, showfliers=False)
        plt.title(f"Distribution across noise levels: {m}")
        plt.xlabel("noise level")
        plt.ylabel(m)
        plt.grid(True, axis="y", alpha=0.3)

        savefig(os.path.join(out_dir, "boxplots", f"boxplot_{m}.png"))
        plt.close()


# -------------------------------
# Main
# -------------------------------

def find_xlsx_files(folder: str) -> List[str]:
    files = []
    for fn in os.listdir(folder):
        if fn.lower().endswith(".xlsx"):
            files.append(os.path.join(folder, fn))
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=str, default=DEFAULT_FOLDER)
    ap.add_argument("--smooth_window", type=int, default=25, help="Rolling mean window for time series plots.")
    ap.add_argument("--max_points", type=int, default=2500, help="Downsample per run to at most this many points (0 disables).")
    ap.add_argument("--no_show", action="store_true", help="Do not display plots interactively (always saves PNGs).")
    ap.add_argument("--metrics", type=str, default="", help="Comma-separated list of metrics to plot. Empty means plot all known metrics present.")
    args = ap.parse_args()

    folder = args.folder
    if not os.path.isdir(folder):
        raise RuntimeError(f"Folder not found: {folder}")

    xlsx_files = find_xlsx_files(folder)
    if not xlsx_files:
        raise RuntimeError(f"No .xlsx files found in {folder}")

    runs: Dict[int, pd.DataFrame] = {}

    for path in xlsx_files:
        lvl = parse_test_level_from_filename(path)
        if lvl is None:
            print(f"Skipping (could not parse level): {path}")
            continue

        try:
            df = load_metrics_xlsx(path)
            runs[lvl] = df
            print(f"Loaded level={lvl:>3} rows={len(df):>6} file={os.path.basename(path)}")
        except Exception as e:
            print(f"Failed loading {path}: {e}")

    if not runs:
        raise RuntimeError("No usable runs loaded. Check filenames and sheets/columns.")

    # Determine metrics available across runs
    all_cols = set()
    for df in runs.values():
        all_cols.update(df.columns.tolist())
    all_cols = sorted(list(all_cols))

    if args.metrics.strip():
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    else:
        metrics = safe_metric_list(all_cols)

    # Filter metrics to those that exist in at least one run
    metrics = [m for m in metrics if any(m in df.columns for df in runs.values())]
    if not metrics:
        raise RuntimeError("No metrics to plot after filtering. Check --metrics or your xlsx columns.")

    out_dir = os.path.join(folder, "plots")
    os.makedirs(out_dir, exist_ok=True)

    # Time series
    plot_time_series_per_metric(
        runs=runs,
        metrics=metrics,
        out_dir=out_dir,
        smooth_window=max(1, int(args.smooth_window)),
        max_points=int(args.max_points),
    )

    # Summary vs noise
    plot_summary_vs_noise(
        runs=runs,
        metrics=metrics,
        out_dir=out_dir,
    )

    # Distributions
    plot_distribution_boxplots(
        runs=runs,
        metrics=metrics,
        out_dir=out_dir,
        max_points=int(args.max_points),
    )

    print(f"\nSaved plots to: {out_dir}")
    print("Also saved summary stats CSV: summary_stats.csv")

    if not args.no_show:
        # Quick index plot: show where the saved files are, without replotting everything.
        # If you want interactive viewing, open the PNGs from the folder.
        plt.figure(figsize=(8, 2))
        plt.axis("off")
        plt.text(0.01, 0.5, f"Plots saved in:\n{out_dir}", fontsize=12)
        plt.show()


if __name__ == "__main__":
    main()
