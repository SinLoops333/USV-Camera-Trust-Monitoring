#!/usr/bin/env python3
"""
Compute alarm thresholds from nominal (clean) trust CSV logs.

Usage:
  # Global threshold (original behaviour)
  python compute_alarm_threshold.py --csv run1.csv run2.csv

  # Per-profile thresholds written into profile JSONs
  python compute_alarm_threshold.py --csv run1.csv run2.csv \\
      --profiles-dir outputs/profiles --write-profiles
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def _quantile_thresholds(trust_values: np.ndarray, q: float) -> dict:
    """Derive warn / alert / hard thresholds from a trust quantile."""
    alarm = float(np.quantile(trust_values, q))
    return {
        "warn_threshold": round(alarm + 0.02, 4),
        "alert_threshold": round(alarm, 4),
        "hard_threshold": round(max(0.0, alarm - 0.08), 4),
        "alarm_threshold": round(alarm, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Compute alarm thresholds from nominal trust CSVs")
    ap.add_argument("--csv", nargs="+", required=True, help="nominal CSV logs (must contain trust_final)")
    ap.add_argument("--q", type=float, default=0.05, help="quantile (default 0.05 = 5th percentile)")
    ap.add_argument(
        "--profile-col",
        default=None,
        help="CSV column with the active profile name (enables per-profile mode)",
    )
    ap.add_argument("--profiles-dir", default=None, help="path to profiles/ directory (for --write-profiles)")
    ap.add_argument(
        "--write-profiles",
        action="store_true",
        help="write alarm_thresholds into each profile JSON in --profiles-dir",
    )
    args = ap.parse_args()

    frames = []
    for p in args.csv:
        df = pd.read_csv(p)
        if "trust_final" not in df.columns:
            raise SystemExit(f"{p}: missing trust_final column")
        df["trust_final"] = pd.to_numeric(df["trust_final"], errors="coerce")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True).dropna(subset=["trust_final"])
    if len(combined) < 50:
        raise SystemExit("Not enough samples to compute threshold")

    # Global threshold
    allv = combined["trust_final"].values
    global_thr = _quantile_thresholds(allv, args.q)
    print(f"global  threshold_q{int(args.q*100):02d} = {global_thr['alarm_threshold']:.6f}")

    # Per-profile thresholds
    profile_thrs: dict = {}
    if args.profile_col and args.profile_col in combined.columns:
        for name, grp in combined.groupby(args.profile_col):
            vals = grp["trust_final"].values
            if vals.size < 30:
                print(f"  {name}: skipped ({vals.size} samples < 30)")
                continue
            thr = _quantile_thresholds(vals, args.q)
            profile_thrs[str(name)] = thr
            print(f"  {name}: alarm={thr['alarm_threshold']:.4f}  warn={thr['warn_threshold']:.4f}  hard={thr['hard_threshold']:.4f}")

    if args.write_profiles and args.profiles_dir:
        source = profile_thrs if profile_thrs else {"_global": global_thr}
        profiles_dir = args.profiles_dir
        if not os.path.isdir(profiles_dir):
            raise SystemExit(f"--profiles-dir not found: {profiles_dir}")
        for fn in sorted(os.listdir(profiles_dir)):
            if not fn.endswith(".json"):
                continue
            name = os.path.splitext(fn)[0]
            thr = profile_thrs.get(name, global_thr)
            path = os.path.join(profiles_dir, fn)
            with open(path, "r") as f:
                d = json.load(f)
            d["alarm_thresholds"] = thr
            with open(path, "w") as f:
                json.dump(d, f, indent=2, sort_keys=True)
            print(f"  wrote alarm_thresholds to {fn}")


if __name__ == "__main__":
    main()

