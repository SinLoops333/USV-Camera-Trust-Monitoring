#!/usr/bin/env python3
"""
Train a residual model for camera trust.

Inputs:
  camera_all_runs.csv  (built earlier)

Outputs (written into camera/outputs):
  - model.joblib
  - predictions.csv
  - eval_by_phenomenon.csv
  - feature_importance.csv

Python: 3.8+
"""

import os
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


# -----------------------------
# Config
# -----------------------------
RANDOM_SEED = 7

# These are the “inputs” to the model.
# We intentionally exclude identifiers and obvious non-sensor fields.
FEATURE_COLS = [
    # timing / pipeline health
    "frame_dt_ms", "mask_ms", "yolo_ms",

    # segmentation signals
    "water_frac", "nonwater_frac", "shore_y", "shore_valid", "shore_std_ema",
    "water_largest_cc_frac", "water_cc_count", "water_edge_density",
    "mask_iou_prev", "mask_flip_frac",

    # detection signals
    "det_total", "det_boat", "boat_best_conf", "boat_best_area_frac",
    "boat_best_cx_norm", "boat_best_cy_norm", "boat_center_dist_norm",
    "boat_best_aspect", "boat_best_water_overlap", "boat_track_iou_prev",
]

# Directions: +1 means higher is healthier. -1 means lower is healthier.
DIR = {
    "frame_dt_ms": -1, "mask_ms": -1, "yolo_ms": -1,

    "water_frac":  0,  # not strictly “good/bad”; we treat via abs z (set 0 to ignore direction)
    "nonwater_frac": 0,
    "shore_y": 0,
    "shore_valid": +1,
    "shore_std_ema": -1,
    "water_largest_cc_frac": +1,
    "water_cc_count": -1,
    "water_edge_density": 0,

    "mask_iou_prev": +1,
    "mask_flip_frac": -1,

    "det_total": 0,
    "det_boat": +1,
    "boat_best_conf": +1,
    "boat_best_area_frac": 0,
    "boat_best_cx_norm": 0,
    "boat_best_cy_norm": 0,
    "boat_center_dist_norm": -1,   # closer to center often better tracking
    "boat_best_aspect": 0,
    "boat_best_water_overlap": +1,
    "boat_track_iou_prev": +1,
}


def robust_stats(x: pd.Series) -> Tuple[float, float]:
    """
    Return (median, IQR). IQR is max(q75-q25, tiny).
    """
    med = float(x.median())
    q25 = float(x.quantile(0.25))
    q75 = float(x.quantile(0.75))
    iqr = max(q75 - q25, 1e-9)
    return med, iqr


def direction_aware_z(df: pd.DataFrame, baseline_stats: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    """
    Compute direction-aware z for each feature. If DIR[col]==0, we use unsigned z magnitude.
    """
    out = pd.DataFrame(index=df.index)
    for col in FEATURE_COLS:
        med, iqr = baseline_stats[col]
        z = (df[col].astype(float) - med) / iqr
        d = DIR.get(col, 0)
        if d == +1:
            out[col] = z
        elif d == -1:
            out[col] = -z
        else:
            out[col] = np.abs(z)
    return out


def build_perf_score(zdir: pd.DataFrame) -> np.ndarray:
    """
    Build a single performance degradation score in [0,1].
    Larger = worse.

    Idea:
      - Take only the "bad" part: negative direction-aware z means moving unhealthy.
      - For unsigned z features, large z is "bad".
      - Aggregate, then squash to [0,1].

    Returns:
      perf_bad in [0,1]
    """
    Z = zdir.copy()

    # For direction-aware features: bad part is negative (since we made +z healthier)
    # For unsigned (abs z) features: everything is “bad” if large.
    bad_parts = []
    for col in FEATURE_COLS:
        d = DIR.get(col, 0)
        if d == 0:
            bad = np.maximum(Z[col].values, 0.0)
        else:
            bad = np.maximum(-Z[col].values, 0.0)
        bad_parts.append(bad)

    bad_sum = np.sum(np.vstack(bad_parts), axis=0)

    # Squash. Tune the scale so typical base-like conditions stay near 0.
    # The constant 8.0 is a reasonable start; you can adjust later.
    perf = 1.0 - np.exp(-bad_sum / 8.0)
    perf = np.clip(perf, 0.0, 1.0)
    return perf


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    camera_root = os.path.normpath(os.path.join(here, os.pardir))
    out_dir = os.path.join(camera_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Prefer canonical data location after folder reorganization.
    in_csv = os.path.join(camera_root, "data", "camera_all_runs.csv")
    if not os.path.exists(in_csv):
        # Legacy fallback for older tree snapshots.
        in_csv = os.path.join(camera_root, "camera_phase2", "camera_all_runs.csv")

    if not os.path.exists(in_csv):
        raise FileNotFoundError(
            "Could not find camera_all_runs.csv in camera/data or legacy camera_phase2."
        )

    df = pd.read_csv(in_csv)

    # Basic cleaning
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    # Baseline subset
    base = df[(df["phenomenon"] == "base") & (df["level"] == 0)].copy()
    if len(base) < 50:
        raise RuntimeError("Baseline seems too small. Need enough base rows to compute robust stats.")

    baseline_stats = {c: robust_stats(base[c]) for c in FEATURE_COLS}

    # Build labels from baseline-relative z
    zdir = direction_aware_z(df, baseline_stats)
    y = build_perf_score(zdir)

    # Features used for learning (raw metrics are fine, but zdir often trains better)
    # We'll train on zdir so the model generalizes across scaling.
    X = zdir.values

    # Grouped CV by run_id so we do not leak temporal adjacency within a run
    groups = df["run_id"].astype(str).values
    gkf = GroupKFold(n_splits=5)

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=RANDOM_SEED,
        min_samples_leaf=8,
        n_jobs=-1,
    )

    # Cross-validated predictions
    yhat = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in gkf.split(X, y, groups):
        model_fold = RandomForestRegressor(
            n_estimators=400,
            random_state=RANDOM_SEED,
            min_samples_leaf=8,
            n_jobs=-1,
        )
        model_fold.fit(X[train_idx], y[train_idx])
        yhat[test_idx] = model_fold.predict(X[test_idx])

    # Train final model on all data
    model.fit(X, y)

    # Save model + baseline stats (needed at inference time)
    bundle = {
        "model": model,
        "baseline_stats": baseline_stats,
        "feature_cols": FEATURE_COLS,
        "dir": DIR,
        "label_desc": "perf_score in [0,1], higher=worse",
    }
    joblib.dump(bundle, os.path.join(out_dir, "model.joblib"))

    # Write predictions
    pred_df = df[["phenomenon", "level", "run_id", "ros_time"]].copy()
    pred_df["perf_score_true"] = y
    pred_df["perf_score_pred"] = np.clip(yhat, 0.0, 1.0)

    pred_path = os.path.join(out_dir, "predictions.csv")
    pred_df.to_csv(pred_path, index=False)

    # Aggregate eval by phenomenon and level
    agg = pred_df.groupby(["phenomenon", "level"], as_index=False).agg(
        n=("perf_score_true", "size"),
        perf_true_mean=("perf_score_true", "mean"),
        perf_pred_mean=("perf_score_pred", "mean"),
        perf_true_p90=("perf_score_true", lambda x: float(np.quantile(x, 0.90))),
        perf_pred_p90=("perf_score_pred", lambda x: float(np.quantile(x, 0.90))),
        mae=("perf_score_true", lambda x: np.nan),  # filled below
    )
    # MAE per group
    maes = []
    for (p, lv), sub in pred_df.groupby(["phenomenon", "level"]):
        maes.append(((p, lv), float(np.mean(np.abs(sub["perf_score_true"] - sub["perf_score_pred"])))))
    mae_map = {k: v for k, v in maes}
    agg["mae"] = agg.apply(lambda r: mae_map[(r["phenomenon"], r["level"])], axis=1)

    eval_path = os.path.join(out_dir, "eval_by_phenomenon.csv")
    agg.to_csv(eval_path, index=False)

    # Feature importance
    importances = model.feature_importances_
    fi = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances}).sort_values("importance", ascending=False)
    fi_path = os.path.join(out_dir, "feature_importance.csv")
    fi.to_csv(fi_path, index=False)

    # Global metrics
    mae_all = float(mean_absolute_error(y, np.clip(yhat, 0.0, 1.0)))
    r2_all = float(r2_score(y, np.clip(yhat, 0.0, 1.0)))

    print("Wrote:", pred_path)
    print("Wrote:", eval_path)
    print("Wrote:", fi_path)
    print("Wrote:", os.path.join(out_dir, "model.joblib"))
    print("CV MAE:", round(mae_all, 4), "CV R2:", round(r2_all, 4))


if __name__ == "__main__":
    main()

