#!/usr/bin/env python3
"""
plot_ai_metrics_progression_rain.py

Loads camera_ai_metrics_logger xlsx outputs for multiple rain tests (base, 20, 40, 60, 80, 100)
and plots:
  1) Per-metric time series across tests (relative time)
  2) Per-metric summary trends vs rain severity level (mean + std error bars)
  3) Per-metric distribution boxplots across levels

Expected folder example:
  <camera>/rain  (auto-detected from script location)

Expected files:
  base.xlsx
  20.xlsx
  40.xlsx
  60.xlsx
  80.xlsx
  100.xlsx

Assumes the workbook contains a sheet named "metrics".
If not, uses the first sheet.

Outputs:
  - PNG plots into: <folder>/plots_rain/
  - Also saves summary CSV: <folder>/plots_rain/summary_stats_rain.csv

Usage:
  python3 plot_rain.py [--folder <path>]

Optional:
  --smooth_window 25
  --max_points 2500       # 0 disables downsampling
  --no_show
"""

import os
import re
import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FOLDER = os.path.normpath(os.path.join(_HERE, os.pardir, "rain"))

TEST_NAME = "RAIN"
X_AXIS_LABEL = "Rain severity level (base=0)"


# -------------------------------
# Helpers
# -------------------------------

def parse_test_level_from_filename(fname: str) -> Optional[int]:
    base = os.path.splitext(os.path.basename(fname))[0].lower()
    if "base" in base:
        return 0
    m = re.search(r"(\d+)", base)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def load_metrics_xlsx(path: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, sheet_name="metrics", engine="openpyxl")
    except Exception:
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").copy()

    if "ros_time" not in df.columns:
        for c in df.columns:
            if c.strip().lower() == "ros_time":
                df.rename(columns={c: "ros_time"}, inplace=True)
                break

    if "ros_time" not in df.columns:
        raise ValueError(f"'ros_time' column not found. Columns={df.columns.tolist()}")

    # numeric conversion
    for c in df.columns:
        if c == "ros_time":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["ros_time"] = pd.to_numeric(df["ros_time"], errors="coerce")
    df = df.dropna(subset=["ros_time"]).copy()
    df = df.sort_values("ros_time").reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("ros_time parsing produced 0 valid rows.")

    t0 = float(df["ros_time"].iloc[0])
    df["t_rel_sec"] = df["ros_time"] - t0
    return df


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=max(2, window // 4), center=True).mean()


def maybe_downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if max_points is None or max_points <= 0:
        return df
    n = len(df)
    if n <= max_points:
        return df
    stride = int(np.ceil(n / max_points))
    return df.iloc[::stride].reset_index(drop=True)


def safe_metric_list(all_cols: List[str]) -> List[str]:
    exclude = {"ros_time", "t_rel_sec", "img_w", "img_h"}
    metrics = [c for c in all_cols if c not in exclude]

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
    levels = sorted(runs.keys())

    for metric in metrics:
        plt.figure(figsize=(11, 6))

        for lvl in levels:
            df = maybe_downsample(runs[lvl], max_points)
            if metric not in df.columns:
                continue

            x = df["t_rel_sec"]
            y = rolling_mean(df[metric], smooth_window)
            label = "base" if lvl == 0 else f"{lvl}"

            plt.plot(x, y, label=label)

        plt.title(f"{TEST_NAME} time series: {metric} (rolling mean={smooth_window})")
        plt.xlabel("t_rel_sec")
        plt.ylabel(metric)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3, fontsize=9)

        savefig(os.path.join(out_dir, "timeseries", f"{TEST_NAME.lower()}_timeseries_{metric}.png"))
        plt.close()


def plot_summary_vs_level(
    runs: Dict[int, pd.DataFrame],
    metrics: List[str],
    out_dir: str,
):
    levels = sorted(runs.keys())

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
            rows.append({"level": lvl, "metric": m, "mean": mean, "std": std, "sem": sem, "n": int(len(s))})

    stats = pd.DataFrame(rows)
    if stats.empty:
        print("No stats computed. Check xlsx columns.")
        return

    for m in metrics:
        sub = stats[stats["metric"] == m].sort_values("level")
        if sub.empty:
            continue

        x = sub["level"].values.astype(float)
        y = sub["mean"].values.astype(float)
        e = sub["sem"].values.astype(float)

        plt.figure(figsize=(9, 5))
        plt.errorbar(x, y, yerr=e, fmt="-o", capsize=4)
        plt.title(f"{TEST_NAME} summary: mean({m}) vs level")
        plt.xlabel(X_AXIS_LABEL)
        plt.ylabel(f"mean {m}")
        plt.grid(True, alpha=0.3)

        savefig(os.path.join(out_dir, "summary_vs_level", f"{TEST_NAME.lower()}_summary_{m}.png"))
        plt.close()

    # Rain-relevant combined overview (same metrics, just re-labeled)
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
            plt.plot(sub["level"].values.astype(float), sub["mean"].values.astype(float), marker="o", label=m)

        plt.title(f"{TEST_NAME} progression overview (means)")
        plt.xlabel(X_AXIS_LABEL)
        plt.ylabel("mean value (raw units)")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9)

        savefig(os.path.join(out_dir, "summary_vs_level", f"{TEST_NAME.lower()}_summary_overview_key_metrics.png"))
        plt.close()

    stats.to_csv(os.path.join(out_dir, f"summary_stats_{TEST_NAME.lower()}.csv"), index=False)


def plot_distribution_boxplots(
    runs: Dict[int, pd.DataFrame],
    metrics: List[str],
    out_dir: str,
    max_points: int,
):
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
            labels.append("base" if lvl == 0 else f"{lvl}")

        if len(data) < 2:
            continue

        plt.figure(figsize=(11, 6))
        plt.boxplot(data, labels=labels, showfliers=False)
        plt.title(f"{TEST_NAME} distribution across levels: {m}")
        plt.xlabel(X_AXIS_LABEL)
        plt.ylabel(m)
        plt.grid(True, axis="y", alpha=0.3)

        savefig(os.path.join(out_dir, "boxplots", f"{TEST_NAME.lower()}_boxplot_{m}.png"))
        plt.close()


# -------------------------------
# Main
# -------------------------------

def find_xlsx_files(folder: str) -> List[str]:
    return sorted([os.path.join(folder, fn) for fn in os.listdir(folder) if fn.lower().endswith(".xlsx")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=str, default=DEFAULT_FOLDER)
    ap.add_argument("--smooth_window", type=int, default=25)
    ap.add_argument("--max_points", type=int, default=2500)
    ap.add_argument("--no_show", action="store_true")
    ap.add_argument("--metrics", type=str, default="", help="Comma-separated list of metrics to plot.")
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
            print(f"Skipping (no level parsed): {path}")
            continue

        try:
            df = load_metrics_xlsx(path)
            runs[lvl] = df
            print(f"Loaded level={lvl:>3} rows={len(df):>6} file={os.path.basename(path)}")
        except Exception as e:
            print(f"Failed loading {path}: {e}")

    if not runs:
        raise RuntimeError("No usable runs loaded. Check filenames/sheets/columns.")

    all_cols = sorted(set().union(*[set(df.columns.tolist()) for df in runs.values()]))

    if args.metrics.strip():
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    else:
        metrics = safe_metric_list(all_cols)

    metrics = [m for m in metrics if any(m in df.columns for df in runs.values())]
    if not metrics:
        raise RuntimeError("No metrics to plot after filtering.")

    out_dir = os.path.join(folder, "plots_rain")
    os.makedirs(out_dir, exist_ok=True)

    plot_time_series_per_metric(
        runs=runs,
        metrics=metrics,
        out_dir=out_dir,
        smooth_window=max(1, int(args.smooth_window)),
        max_points=int(args.max_points),
    )

    plot_summary_vs_level(runs=runs, metrics=metrics, out_dir=out_dir)

    plot_distribution_boxplots(
        runs=runs,
        metrics=metrics,
        out_dir=out_dir,
        max_points=int(args.max_points),
    )

    print(f"\nSaved plots to: {out_dir}")
    print(f"Saved summary CSV: {os.path.join(out_dir, f'summary_stats_{TEST_NAME.lower()}.csv')}")

    if not args.no_show:
        plt.figure(figsize=(8, 2))
        plt.axis("off")
        plt.text(0.01, 0.5, f"Plots saved in:\n{out_dir}", fontsize=12)
        plt.show()


if __name__ == "__main__":
    main()
