#!/usr/bin/env python3
"""
Offline replay through the adaptive trust engine.

Reads a CSV (e.g. camera_all_runs.csv), streams each row through
AdaptiveTrustEngine.update(), and writes per-row trust results.

Usage example:
    python3 test_adaptive_on_csv.py \
        --csv camera_all_runs.csv \
        --model outputs/model.joblib \
        --out   outputs/adaptive_results.csv \
        --state outputs/state_replay.json
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.normpath(os.path.join(HERE, os.pardir, "lib"))
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

from adaptive_trust_engine import AdaptiveTrustEngine


def main():
    ap = argparse.ArgumentParser(description="Offline replay through AdaptiveTrustEngine")
    ap.add_argument("--csv", required=True, help="Input CSV (e.g. camera_all_runs.csv)")
    ap.add_argument("--model", required=True, help="Path to model.joblib")
    ap.add_argument("--state", default="", help="State JSON path (loaded if exists, saved at end)")
    ap.add_argument("--init_state", default="", help="Initial state JSON to bootstrap from (optional)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--phenomenon", default="", help="Filter by phenomenon (optional)")
    ap.add_argument("--level", type=int, default=-1, help="Filter by level (optional, -1 = all)")
    ap.add_argument("--beta", type=float, default=0.30)
    ap.add_argument("--calib_samples", type=int, default=300)
    ap.add_argument("--learn_enabled", action="store_true", default=False)
    ap.add_argument("--max_rows", type=int, default=0, help="Cap rows (0 = all)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.phenomenon:
        df = df[df["phenomenon"] == args.phenomenon]
    if args.level >= 0:
        df = df[df["level"] == args.level]

    if "ros_time" in df.columns:
        df = df.sort_values(["run_id", "ros_time"]).reset_index(drop=True)
    else:
        df = df.sort_values(["run_id"]).reset_index(drop=True)

    if args.max_rows and args.max_rows > 0:
        df = df.iloc[: args.max_rows].copy()

    eng = AdaptiveTrustEngine(
        model_path=args.model,
        state_path=args.state if args.state else None,
        init_state_path=args.init_state if args.init_state else None,
        beta=args.beta,
        calib_samples=args.calib_samples,
        learn_enabled=args.learn_enabled,
    )

    outs = []
    calib_rows = 0

    for _, r in df.iterrows():
        metrics = {}
        for k, v in r.items():
            try:
                fv = float(v)
                if np.isfinite(fv):
                    metrics[k] = fv
            except (TypeError, ValueError):
                pass

        result = eng.update(metrics)

        if result is None:
            calib_rows += 1
            continue

        outs.append(
            {
                "run_id": r.get("run_id", ""),
                "phenomenon": r.get("phenomenon", ""),
                "level": r.get("level", ""),
                "ros_time": metrics.get("ros_time", float("nan")),
                "trust_final": result["trust_final"],
                "trust_curve": result["trust_curve"],
                "trust_ml": result["trust_ml"],
                "trust_conf": result["trust_conf"],
                "perf_pred": result["perf_pred"],
                "bad_mean": result["bad_mean"],
                "x_missing_frac": result["x_missing_frac"],
                "curve_top_causes": result["curve_top_causes"],
            }
        )

    out_df = pd.DataFrame(outs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    if args.state:
        eng.save_state(args.state)
        print("Saved state:", args.state)

    print("Wrote:", args.out)
    print(f"Total rows: {len(df)}, Calibration: {calib_rows}, Output: {len(outs)}")


if __name__ == "__main__":
    main()
