#!/usr/bin/env python3
"""
plot_ai_metrics_progression_drop.py

Loads camera_ai_metrics_logger xlsx outputs for multiple DROP tests and plots:
  1) Per-metric time series across tests (relative time)
  2) Per-metric summary trends vs drop probability level (mean + std error bars)
  3) Per-metric distribution boxplots across levels
  4) DROP-focused plots:
     - Observed output FPS vs drop_prob
     - Estimated drop rate vs drop_prob
     - frame_dt_ms quantiles vs drop_prob
     - Long-gap rate (fraction of frames with dt > threshold) vs drop_prob

Expected folder example:
  <camera>/drop  (auto-detected from script location)

Expected files:
  base.xlsx
  2.xlsx  (meaning drop_prob=0.02)  OR  02.xlsx  OR  0.02.xlsx  OR  drop_2.xlsx etc.
  5.xlsx
  10.xlsx
  20.xlsx
  50.xlsx
  100.xlsx

Level parsing rules:
  - "base" -> 0
  - Otherwise the first number in filename is used.
  - If filename contains a decimal like "0.1", it is interpreted as probability directly.
  - If filename is integer like "10", it is interpreted as percent -> 0.10
    (Unless you disable percent_mode)

Assumes workbook contains a sheet named "metrics"; if not, uses first sheet.

Outputs:
  - PNG plots into: <folder>/plots_drop/
  - Saves summary CSV: <folder>/plots_drop/summary_stats_drop.csv
  - Saves drop CSV:    <folder>/plots_drop/drop_stats_drop.csv

Usage:
  python3 plot_drop.py [--folder <path>]

Optional:
  --smooth_window 25
  --max_points 2500       # 0 disables downsampling
  --no_show
  --percent_mode          # default True: integers are treated as percent
  --gap_ms 100            # threshold for "long gap" metric
"""

import os
import re
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FOLDER = os.path.normpath(os.path.join(_HERE, os.pardir, "drop"))

TEST_NAME = "DROP"
X_AXIS_LABEL = "drop_prob (probability, base=0)"
PLOTS_SUBDIR = "plots_drop"


# -------------------------------
# Helpers
# -------------------------------

def _extract_first_number_token(stem: str) -> Optional[str]:
    """
    Returns first numeric token, allowing decimals:
      e.g., "0.1" "10" "02" "drop_0.02_test"
    """
    m = re.search(r"(\d+\.\d+|\d+)", stem)
    if not m:
        return None
    return m.group(1)


def parse_level_from_filename(fname: str, percent_mode: bool = True) -> Optional[float]:
    """
    Interprets filename into drop_prob level.

    - base -> 0.0
    - "0.1" -> 0.1
    - "10"  -> 0.10 (if percent_mode True), else 10.0
    """
    stem = os.path.splitext(os.path.basename(fname))[0].lower()
    if "base" in stem:
        return 0.0

    tok = _extract_first_number_token(stem)
    if tok is None:
        return None

    try:
        if "." in tok:
            v = float(tok)
            # e.g. "0.1" already a probability
            return float(np.clip(v, 0.0, 1.0))
        else:
            iv = int(tok)
            if percent_mode:
                return float(np.clip(iv / 100.0, 0.0, 1.0))
            return float(iv)
    except Exception:
        return None


def load_metrics_xlsx(path: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, sheet_name="metrics", engine="openpyxl")
    except Exception:
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").copy()

    # normalize ros_time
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

    # ensure frame_dt_ms exists if possible
    if "frame_dt_ms" in df.columns:
        df["frame_dt_ms"] = pd.to_numeric(df["frame_dt_ms"], errors="coerce")
    else:
        # derive from ros_time
        dt = df["ros_time"].diff().fillna(0.0) * 1000.0
        df["frame_dt_ms"] = dt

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
        # DROP is about timing, so put dt first
        "frame_dt_ms",

        # WaterSeg
        "water_frac", "nonwater_frac", "shore_y", "shore_valid", "shore_std_ema",
        "water_largest_cc_frac", "water_cc_count", "water_edge_density",
        "mask_iou_prev", "mask_flip_frac", "mask_ms",

        # YOLO
        "yolo_ms", "det_total", "det_boat",
        "boat_best_conf", "boat_best_area_frac",
        "boat_best_cx_norm", "boat_best_cy_norm", "boat_center_dist_norm",
        "boat_best_aspect", "boat_best_water_overlap", "boat_track_iou_prev",
    ]
    out = [m for m in preferred if m in metrics]
    out += [m for m in metrics if m not in out]
    return out


def savefig(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight")


def _format_level_label(level: float) -> str:
    if abs(level) < 1e-9:
        return "base"
    # show as percent for readability
    return f"{level * 100:.0f}%"


def _compute_observed_fps(df: pd.DataFrame) -> float:
    if df is None or len(df) < 2:
        return 0.0
    dur = float(df["t_rel_sec"].iloc[-1] - df["t_rel_sec"].iloc[0])
    if dur <= 1e-9:
        return 0.0
    return float((len(df) - 1) / dur)


def _estimate_base_period_ms(base_df: Optional[pd.DataFrame]) -> float:
    if base_df is None or len(base_df) < 5:
        return 33.33
    dt = base_df["frame_dt_ms"].dropna().values
    if len(dt) < 5:
        return 33.33
    # robust typical dt: median, clipped
    med = float(np.median(dt))
    return float(np.clip(med, 5.0, 200.0))


def _estimate_drop_rate_from_dt(df: pd.DataFrame, base_period_ms: float) -> float:
    """
    Approx drop rate estimate using dt inflation:
      expected_frames_between = dt / base_period
      dropped_between = max(0, round(expected) - 1)
    """
    if df is None or len(df) < 3:
        return 0.0
    dt = df["frame_dt_ms"].dropna().values
    if len(dt) < 3:
        return 0.0

    bp = float(max(1e-6, base_period_ms))
    # ignore the first dt if it's 0
    dt = dt[1:] if len(dt) > 1 else dt
    expected = dt / bp

    dropped = np.maximum(0.0, np.round(expected) - 1.0)
    received = float(len(df) - 1)
    total = received + float(dropped.sum())
    if total <= 1e-9:
        return 0.0
    return float(dropped.sum() / total)


# -------------------------------
# Plotting
# -------------------------------

def plot_time_series_per_metric(
    runs: Dict[float, pd.DataFrame],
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
            label = _format_level_label(lvl)

            plt.plot(x, y, label=label)

        plt.title(f"{TEST_NAME} time series: {metric} (rolling mean={smooth_window})")
        plt.xlabel("t_rel_sec")
        plt.ylabel(metric)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3, fontsize=9)

        savefig(os.path.join(out_dir, "timeseries", f"{TEST_NAME.lower()}_timeseries_{metric}.png"))
        plt.close()


def plot_summary_vs_level(
    runs: Dict[float, pd.DataFrame],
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
        plt.title(f"{TEST_NAME} summary: mean({m}) vs drop_prob")
        plt.xlabel(X_AXIS_LABEL)
        plt.ylabel(f"mean {m}")
        plt.grid(True, alpha=0.3)

        savefig(os.path.join(out_dir, "summary_vs_level", f"{TEST_NAME.lower()}_summary_{m}.png"))
        plt.close()

    # DROP-focused combined overview (means)
    key_metrics = [
        "frame_dt_ms",
        "yolo_ms",
        "mask_ms",
        "det_boat",
        "boat_best_conf",
        "mask_iou_prev",
        "mask_flip_frac",
        "shore_std_ema",
        "water_edge_density",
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
    runs: Dict[float, pd.DataFrame],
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
            labels.append(_format_level_label(lvl))

        if len(data) < 2:
            continue

        plt.figure(figsize=(11, 6))
        plt.boxplot(data, labels=labels, showfliers=False)
        plt.title(f"{TEST_NAME} distribution across drop_prob: {m}")
        plt.xlabel(X_AXIS_LABEL)
        plt.ylabel(m)
        plt.grid(True, axis="y", alpha=0.3)

        savefig(os.path.join(out_dir, "boxplots", f"{TEST_NAME.lower()}_boxplot_{m}.png"))
        plt.close()


def plot_drop_specific(
    runs: Dict[float, pd.DataFrame],
    out_dir: str,
    gap_ms: float,
):
    """
    Plots:
      - observed FPS vs level
      - estimated drop rate vs level
      - frame_dt quantiles vs level
      - long-gap rate vs level
    """
    levels = sorted(runs.keys())
    base_df = runs.get(0.0, None)
    base_period_ms = _estimate_base_period_ms(base_df)

    drop_rows = []
    for lvl in levels:
        df = runs[lvl]
        fps = _compute_observed_fps(df)
        est_drop = _estimate_drop_rate_from_dt(df, base_period_ms=base_period_ms)

        dts = df["frame_dt_ms"].dropna().values
        if len(dts) > 0:
            q50 = float(np.quantile(dts, 0.50))
            q90 = float(np.quantile(dts, 0.90))
            q99 = float(np.quantile(dts, 0.99))
            long_gap = float((dts > float(gap_ms)).mean())
        else:
            q50 = q90 = q99 = 0.0
            long_gap = 0.0

        drop_rows.append({
            "level": float(lvl),
            "level_label": _format_level_label(lvl),
            "base_period_ms_used": float(base_period_ms),
            "observed_fps": float(fps),
            "est_drop_rate": float(est_drop),
            "dt_q50_ms": float(q50),
            "dt_q90_ms": float(q90),
            "dt_q99_ms": float(q99),
            "long_gap_rate": float(long_gap),
            "gap_ms": float(gap_ms),
            "n_frames": int(len(df)),
        })

    ds = pd.DataFrame(drop_rows)
    ds.to_csv(os.path.join(out_dir, f"drop_stats_{TEST_NAME.lower()}.csv"), index=False)

    x = ds["level"].values.astype(float)

    # FPS vs level
    plt.figure(figsize=(9, 5))
    plt.plot(x, ds["observed_fps"].values.astype(float), marker="o")
    plt.title(f"{TEST_NAME}: observed FPS vs drop_prob")
    plt.xlabel(X_AXIS_LABEL)
    plt.ylabel("observed FPS")
    plt.grid(True, alpha=0.3)
    savefig(os.path.join(out_dir, "drop_specific", f"{TEST_NAME.lower()}_fps_vs_drop_prob.png"))
    plt.close()

    # estimated drop rate vs level
    plt.figure(figsize=(9, 5))
    plt.plot(x, ds["est_drop_rate"].values.astype(float), marker="o")
    plt.title(f"{TEST_NAME}: estimated drop rate vs drop_prob (from frame_dt)")
    plt.xlabel(X_AXIS_LABEL)
    plt.ylabel("estimated drop rate (0..1)")
    plt.grid(True, alpha=0.3)
    savefig(os.path.join(out_dir, "drop_specific", f"{TEST_NAME.lower()}_est_drop_rate_vs_drop_prob.png"))
    plt.close()

    # dt quantiles
    plt.figure(figsize=(10, 6))
    plt.plot(x, ds["dt_q50_ms"].values.astype(float), marker="o", label="dt q50")
    plt.plot(x, ds["dt_q90_ms"].values.astype(float), marker="o", label="dt q90")
    plt.plot(x, ds["dt_q99_ms"].values.astype(float), marker="o", label="dt q99")
    plt.title(f"{TEST_NAME}: frame_dt_ms quantiles vs drop_prob")
    plt.xlabel(X_AXIS_LABEL)
    plt.ylabel("frame_dt_ms (ms)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(os.path.join(out_dir, "drop_specific", f"{TEST_NAME.lower()}_dt_quantiles_vs_drop_prob.png"))
    plt.close()

    # long gap rate
    plt.figure(figsize=(9, 5))
    plt.plot(x, ds["long_gap_rate"].values.astype(float), marker="o")
    plt.title(f"{TEST_NAME}: long-gap rate vs drop_prob (dt > {gap_ms:.0f} ms)")
    plt.xlabel(X_AXIS_LABEL)
    plt.ylabel("fraction of frames with long gap")
    plt.grid(True, alpha=0.3)
    savefig(os.path.join(out_dir, "drop_specific", f"{TEST_NAME.lower()}_long_gap_rate_vs_drop_prob.png"))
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
    ap.add_argument("--percent_mode", action="store_true", default=True,
                    help="Default True: integer filenames are treated as percent (10 -> 0.10).")
    ap.add_argument("--no_percent_mode", action="store_true",
                    help="If set, disables percent_mode (integers stay as-is).")
    ap.add_argument("--gap_ms", type=float, default=100.0,
                    help="Threshold for 'long gap' metric (dt > gap_ms).")
    args = ap.parse_args()

    percent_mode = bool(args.percent_mode) and (not bool(args.no_percent_mode))

    folder = args.folder
    if not os.path.isdir(folder):
        raise RuntimeError(f"Folder not found: {folder}")

    xlsx_files = find_xlsx_files(folder)
    if not xlsx_files:
        raise RuntimeError(f"No .xlsx files found in {folder}")

    runs: Dict[float, pd.DataFrame] = {}
    for path in xlsx_files:
        lvl = parse_level_from_filename(path, percent_mode=percent_mode)
        if lvl is None:
            print(f"Skipping (no level parsed): {path}")
            continue

        try:
            df = load_metrics_xlsx(path)
            runs[float(lvl)] = df
            print(f"Loaded level={lvl:>6.3f} rows={len(df):>6} file={os.path.basename(path)}")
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

    out_dir = os.path.join(folder, PLOTS_SUBDIR)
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

    plot_drop_specific(
        runs=runs,
        out_dir=out_dir,
        gap_ms=float(args.gap_ms),
    )

    print(f"\nSaved plots to: {out_dir}")
    print(f"Saved summary CSV: {os.path.join(out_dir, f'summary_stats_{TEST_NAME.lower()}.csv')}")
    print(f"Saved drop CSV:    {os.path.join(out_dir, f'drop_stats_{TEST_NAME.lower()}.csv')}")

    if not args.no_show:
        plt.figure(figsize=(8, 2))
        plt.axis("off")
        plt.text(0.01, 0.5, f"Plots saved in:\n{out_dir}", fontsize=12)
        plt.show()


if __name__ == "__main__":
    main()
