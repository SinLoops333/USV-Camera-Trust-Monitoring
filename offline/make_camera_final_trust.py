#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_csv", required=True, help="outputs/predictions.csv from training script")
    ap.add_argument("--trust_curve_by_run_csv", required=True, help="camera_trust_curve_by_run.csv (prior)")
    ap.add_argument("--out_dir", required=True, help="camera/outputs")
    ap.add_argument("--beta", type=float, default=0.6, help="blend weight toward ML trust (0..1)")
    ap.add_argument("--alarm_trust", type=float, default=0.40, help="trust threshold for alarm")
    ap.add_argument("--collapse_perf", type=float, default=0.95, help="perf_score threshold for collapse (higher is worse)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(args.predictions_csv)
    prior = pd.read_csv(args.trust_curve_by_run_csv)

    # Prior trust per run
    prior = prior[["run_id", "phenomenon", "level", "camera_trust_curve"]].copy()
    prior["camera_trust_curve"] = pd.to_numeric(prior["camera_trust_curve"], errors="coerce")

    # Predictions per frame
    pred["perf_score_pred"] = pd.to_numeric(pred["perf_score_pred"], errors="coerce")
    pred["perf_score_true"] = pd.to_numeric(pred["perf_score_true"], errors="coerce")
    pred["ros_time"] = pd.to_numeric(pred["ros_time"], errors="coerce")

    # Convert learned degradation into ML trust in [0,1]
    # perf_score is "higher=worse", so trust_ml = 1 - perf
    pred["camera_trust_ml"] = clamp01(1.0 - pred["perf_score_pred"])

    # Merge run prior into each frame
    df = pred.merge(prior, on=["run_id", "phenomenon", "level"], how="left")

    # Final trust blend
    beta = float(args.beta)
    df["camera_trust_final"] = clamp01((1.0 - beta) * df["camera_trust_curve"] + beta * df["camera_trust_ml"])

    # Write per-frame trust
    out_frames = out_dir / "final_trust_frames.csv"
    df.to_csv(out_frames, index=False)

    # Summary by phenomenon and level
    summary = df.groupby(["phenomenon", "level"], as_index=False).agg(
        n=("camera_trust_final", "size"),
        trust_curve_mean=("camera_trust_curve", "mean"),
        trust_ml_mean=("camera_trust_ml", "mean"),
        trust_final_mean=("camera_trust_final", "mean"),
        trust_final_p10=("camera_trust_final", lambda x: float(np.quantile(x, 0.10))),
        trust_final_p50=("camera_trust_final", lambda x: float(np.quantile(x, 0.50))),
        trust_final_p90=("camera_trust_final", lambda x: float(np.quantile(x, 0.90))),
        perf_pred_mean=("perf_score_pred", "mean"),
    )
    out_summary = out_dir / "trust_summary_by_level.csv"
    summary.to_csv(out_summary, index=False)

    # Early detection: compare first alarm vs first collapse per run
    alarm_thr = float(args.alarm_trust)
    collapse_thr = float(args.collapse_perf)

    rows = []
    for run_id, g in df.sort_values("ros_time").groupby("run_id"):
        phen = str(g["phenomenon"].iloc[0])
        lvl = int(g["level"].iloc[0])

        # first time trust goes below alarm threshold
        alarm_idx = g.index[g["camera_trust_final"] < alarm_thr]
        t_alarm = float(g.loc[alarm_idx[0], "ros_time"]) if len(alarm_idx) else np.nan

        # first time predicted performance crosses "collapse" threshold
        collapse_idx = g.index[g["perf_score_pred"] > collapse_thr]
        t_collapse = float(g.loc[collapse_idx[0], "ros_time"]) if len(collapse_idx) else np.nan

        lead = np.nan
        if np.isfinite(t_alarm) and np.isfinite(t_collapse):
            lead = float(t_collapse - t_alarm)

        rows.append(
            {
                "run_id": run_id,
                "phenomenon": phen,
                "level": lvl,
                "t_alarm": t_alarm,
                "t_collapse": t_collapse,
                "lead_time_sec": lead,
                "alarm_happened": int(np.isfinite(t_alarm)),
                "collapse_happened": int(np.isfinite(t_collapse)),
            }
        )

    early = pd.DataFrame(rows).sort_values(["phenomenon", "level", "run_id"])
    out_early = out_dir / "early_detection_summary.csv"
    early.to_csv(out_early, index=False)

    # Aggregate lead time stats by phenomenon and level (only where both happened)
    lead_ok = early[np.isfinite(early["lead_time_sec"])].copy()
    if len(lead_ok):
        lead_stats = lead_ok.groupby(["phenomenon", "level"], as_index=False).agg(
            n=("lead_time_sec", "size"),
            lead_mean=("lead_time_sec", "mean"),
            lead_p10=("lead_time_sec", lambda x: float(np.quantile(x, 0.10))),
            lead_p50=("lead_time_sec", lambda x: float(np.quantile(x, 0.50))),
            lead_p90=("lead_time_sec", lambda x: float(np.quantile(x, 0.90))),
        )
    else:
        lead_stats = pd.DataFrame(columns=["phenomenon", "level", "n", "lead_mean", "lead_p10", "lead_p50", "lead_p90"])

    out_lead_stats = out_dir / "early_detection_by_level.csv"
    lead_stats.to_csv(out_lead_stats, index=False)

    print("Wrote:")
    print(" ", out_frames)
    print(" ", out_summary)
    print(" ", out_early)
    print(" ", out_lead_stats)


if __name__ == "__main__":
    main()

