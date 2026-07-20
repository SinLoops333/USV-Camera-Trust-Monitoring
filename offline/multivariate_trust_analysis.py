#!/usr/bin/env python3
"""
Multivariate trust analysis -- offline diagnostic pipeline.

Computes robust multivariate baselines (Ledoit-Wolf covariance), per-frame
Mahalanobis distance with chi-squared p-values, GMM fits on nominal data,
and compares these signals against the existing diagonal trust-curve scores.

Outputs (to --out_dir):
  multivariate_baseline.json   Robust center + covariance + eigenanalysis
  per_frame_scores.csv         D_M, p_chi2, diag_D, trust_curve per frame
  per_run_comparison.csv       Run-level aggregation + existing trust scores
  gmm_results.json             BIC, component params for K=1..max_k
  per_frame_gmm.csv            GMM log-likelihood + component posteriors
  roc_pr_results.json          AUC-ROC, AUC-PR for stress detection
  threshold_calibration.csv    Score -> nominal false-alarm rate mapping
  analysis_summary.txt         Human-readable summary of all results

Usage:
  python multivariate_trust_analysis.py \\
      --all_runs_csv    data/camera_all_runs.csv \\
      --trust_by_run    data/camera_trust_curve_by_run.csv \\
      --out_dir         outputs/multivariate_analysis
"""
import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.mixture import GaussianMixture

TRUST_METRICS = [
    "mask_iou_prev",
    "mask_flip_frac",
    "shore_std_ema",
    "water_edge_density",
    "boat_best_conf",
    "boat_track_iou_prev",
]

METRIC_POLARITY = {
    "mask_iou_prev": +1,
    "mask_flip_frac": -1,
    "shore_std_ema": -1,
    "water_edge_density": 0,
    "boat_best_conf": +1,
    "boat_track_iou_prev": +1,
}

DEFAULT_WEIGHTS = {
    "mask_iou_prev": 1.0,
    "mask_flip_frac": 1.0,
    "shore_std_ema": 1.0,
    "water_edge_density": 1.0,
    "boat_best_conf": 1.0,
    "boat_track_iou_prev": 1.0,
}

IQR_FLOOR = 0.02
CURVE_KAPPA = 2.50
BOAT_CONF_MIN = 0.05
BOAT_DET_MIN = 0.0
BOAT_IOU_MIN = 0.01


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_and_prepare(
    csv_path: str,
    metrics: List[str],
    require_boat: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all-runs CSV, filter valid frames, split nominal / stress."""
    df = pd.read_csv(csv_path)
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    if require_boat:
        boat_gated = {"boat_best_conf", "boat_track_iou_prev"}
        has_boat_metrics = boat_gated.intersection(metrics)
        if has_boat_metrics:
            df = df[
                (df["det_boat"].fillna(0) > BOAT_DET_MIN)
                & (df["boat_best_conf"].fillna(0) >= BOAT_CONF_MIN)
                & (df["boat_track_iou_prev"].fillna(0) > BOAT_IOU_MIN)
            ].copy()

    df = df.dropna(subset=metrics).reset_index(drop=True)
    nominal = df[(df["phenomenon"] == "base") & (df["level"] == 0)]
    stress = df[(df["phenomenon"] != "base") | (df["level"] != 0)]
    return df, nominal, stress


# ---------------------------------------------------------------------------
# Robust covariance baseline
# ---------------------------------------------------------------------------

def compute_robust_baseline(
    nominal: pd.DataFrame,
    metrics: List[str],
    method: str = "ledoit_wolf",
) -> Dict:
    """Fit robust center + covariance from nominal frames."""
    X = nominal[metrics].values

    if method == "mcd":
        est = MinCovDet(random_state=42).fit(X)
    else:
        est = LedoitWolf().fit(X)

    mu = est.location_
    Sigma = est.covariance_
    evals, evecs = np.linalg.eigh(Sigma)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]

    med = np.median(X, axis=0)
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = np.maximum(q3 - q1, IQR_FLOOR)

    diag_var = np.diag(Sigma)
    corr = Sigma / np.sqrt(np.outer(diag_var, diag_var) + 1e-30)

    return {
        "method": method,
        "n_nominal_frames": int(len(X)),
        "d": len(metrics),
        "metrics": metrics,
        "mu": mu.tolist(),
        "median": med.tolist(),
        "iqr": iqr.tolist(),
        "covariance": Sigma.tolist(),
        "correlation": corr.tolist(),
        "eigenvalues": evals.tolist(),
        "eigenvectors": evecs.tolist(),
        "explained_variance_ratio": (evals / evals.sum()).tolist(),
    }


# ---------------------------------------------------------------------------
# Mahalanobis distance
# ---------------------------------------------------------------------------

def compute_mahalanobis(
    df: pd.DataFrame,
    metrics: List[str],
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame Mahalanobis distance and chi-squared survival p-value."""
    X = df[metrics].values
    Sigma_inv = np.linalg.inv(Sigma)
    diff = X - mu
    D_sq = np.einsum("ij,jk,ik->i", diff, Sigma_inv, diff)
    D_sq = np.maximum(D_sq, 0.0)
    D_M = np.sqrt(D_sq)
    d = len(metrics)
    p_chi2 = chi2.sf(D_sq, df=d)
    return D_M, p_chi2


def compute_diagonal_distance(
    df: pd.DataFrame,
    metrics: List[str],
    med: np.ndarray,
    iqr: np.ndarray,
) -> np.ndarray:
    """Diagonal Mahalanobis analogue: sqrt(sum((x-med)^2 / iqr^2))."""
    X = df[metrics].values
    z = (X - med) / iqr
    return np.sqrt(np.sum(z ** 2, axis=1))


# ---------------------------------------------------------------------------
# Current-system trust curve (per-frame replica)
# ---------------------------------------------------------------------------

def compute_per_frame_trust_curve(
    df: pd.DataFrame,
    metrics: List[str],
    med: np.ndarray,
    iqr: np.ndarray,
    polarity: Dict[str, int],
    weights: Dict[str, float],
    kappa: float = CURVE_KAPPA,
) -> np.ndarray:
    """Replicate the diagonal trust-curve logic from AdaptiveTrustEngine."""
    X = df[metrics].values
    z = (X - med) / iqr

    bad = np.zeros_like(z)
    for i, m in enumerate(metrics):
        p = polarity.get(m, 0)
        if p == 1:
            bad[:, i] = np.maximum(0.0, -z[:, i])
        elif p == -1:
            bad[:, i] = np.maximum(0.0, z[:, i])
        else:
            bad[:, i] = np.abs(z[:, i])

    w = np.array([weights.get(m, 1.0) for m in metrics])
    w_norm = w / w.sum()
    bad_mean = bad @ w_norm
    trust = np.exp(-bad_mean / kappa)
    return trust


# ---------------------------------------------------------------------------
# GMM fitting
# ---------------------------------------------------------------------------

def fit_gmm(
    nominal: pd.DataFrame,
    metrics: List[str],
    max_k: int = 3,
    covariance_type: str = "full",
) -> Dict:
    """Fit Gaussian mixtures K=1..max_k on nominal data, return BIC + params."""
    X = nominal[metrics].values
    results = {}
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            n_init=5,
            random_state=42,
        )
        gmm.fit(X)
        bic = gmm.bic(X)
        aic = gmm.aic(X)
        results[k] = {
            "k": k,
            "bic": float(bic),
            "aic": float(aic),
            "converged": bool(gmm.converged_),
            "n_iter": int(gmm.n_iter_),
            "weights": gmm.weights_.tolist(),
            "means": gmm.means_.tolist(),
        }
        if covariance_type == "full":
            results[k]["covariances"] = [c.tolist() for c in gmm.covariances_]
    best_k = min(results, key=lambda k: results[k]["bic"])
    return {"best_k": best_k, "covariance_type": covariance_type, "components": results}


def score_gmm(
    df: pd.DataFrame,
    nominal: pd.DataFrame,
    metrics: List[str],
    best_k: int,
    covariance_type: str = "full",
) -> Tuple[np.ndarray, np.ndarray]:
    """Score all frames under the best-K GMM."""
    X_nom = nominal[metrics].values
    X_all = df[metrics].values
    gmm = GaussianMixture(
        n_components=best_k,
        covariance_type=covariance_type,
        n_init=5,
        random_state=42,
    )
    gmm.fit(X_nom)
    log_lik = gmm.score_samples(X_all)
    posteriors = gmm.predict_proba(X_all)
    return log_lik, posteriors


# ---------------------------------------------------------------------------
# Comparison with existing trust scores
# ---------------------------------------------------------------------------

def compare_with_trust(
    per_frame: pd.DataFrame,
    trust_by_run_path: str,
) -> pd.DataFrame:
    """Merge per-run aggregated Mahalanobis with existing trust_curve scores."""
    run_agg = per_frame.groupby("run_id").agg(
        phenomenon=("phenomenon", "first"),
        level=("level", "first"),
        D_M_mean=("D_M", "mean"),
        D_M_median=("D_M", "median"),
        D_M_p95=("D_M", lambda x: float(np.percentile(x, 95))),
        diag_D_mean=("diag_D", "mean"),
        trust_curve_mean=("trust_curve_replica", "mean"),
        p_chi2_median=("p_chi2", "median"),
        gmm_loglik_mean=("gmm_loglik", "mean"),
        n_frames=("D_M", "size"),
    ).reset_index()

    if trust_by_run_path and os.path.isfile(trust_by_run_path):
        existing = pd.read_csv(trust_by_run_path)
        existing = existing.rename(columns={"camera_trust_curve": "existing_trust_curve"})
        run_agg = run_agg.merge(
            existing[["run_id", "existing_trust_curve"]],
            on="run_id",
            how="left",
        )
    return run_agg


# ---------------------------------------------------------------------------
# ROC / PR
# ---------------------------------------------------------------------------

def compute_roc_pr(
    per_frame: pd.DataFrame,
) -> Dict:
    """Binary classification: nominal (0) vs stress (1) using various scores."""
    labels = ((per_frame["phenomenon"] != "base") | (per_frame["level"] != 0)).astype(int).values
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"error": "degenerate labels (all same class)"}

    results = {}
    for score_col, higher_is_worse in [
        ("D_M", True),
        ("diag_D", True),
        ("gmm_loglik", False),
        ("trust_curve_replica", False),
    ]:
        if score_col not in per_frame.columns:
            continue
        vals = per_frame[score_col].values
        if not higher_is_worse:
            vals = -vals
        mask = np.isfinite(vals)
        if mask.sum() < 10:
            continue
        v, lab = vals[mask], labels[mask]
        auc_roc = float(roc_auc_score(lab, v))
        auc_pr = float(average_precision_score(lab, v))

        fpr, tpr, thr_roc = roc_curve(lab, v)
        prec, rec, thr_pr = precision_recall_curve(lab, v)
        results[score_col] = {
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "roc_fpr": fpr[::max(1, len(fpr) // 200)].tolist(),
            "roc_tpr": tpr[::max(1, len(tpr) // 200)].tolist(),
            "pr_precision": prec[::max(1, len(prec) // 200)].tolist(),
            "pr_recall": rec[::max(1, len(rec) // 200)].tolist(),
        }
    return results


# ---------------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------------

def calibrate_thresholds(
    per_frame: pd.DataFrame,
    score_cols: List[str],
    n_points: int = 50,
) -> pd.DataFrame:
    """For each score, compute nominal false-alarm rate at evenly-spaced thresholds."""
    nominal_mask = (per_frame["phenomenon"] == "base") & (per_frame["level"] == 0)
    stress_mask = ~nominal_mask
    rows = []
    for col in score_cols:
        if col not in per_frame.columns:
            continue
        vals = per_frame[col].dropna()
        lo, hi = float(vals.quantile(0.01)), float(vals.quantile(0.99))
        thresholds = np.linspace(lo, hi, n_points)
        nom_vals = per_frame.loc[nominal_mask, col].dropna().values
        stress_vals = per_frame.loc[stress_mask, col].dropna().values
        for thr in thresholds:
            nom_exceed = float(np.mean(nom_vals > thr)) if len(nom_vals) > 0 else np.nan
            stress_exceed = float(np.mean(stress_vals > thr)) if len(stress_vals) > 0 else np.nan
            rows.append({
                "score": col,
                "threshold": float(thr),
                "nominal_exceed_rate": nom_exceed,
                "stress_exceed_rate": stress_exceed,
                "nominal_n": len(nom_vals),
                "stress_n": len(stress_vals),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------

def generate_summary(
    baseline: Dict,
    run_comparison: pd.DataFrame,
    roc_pr: Dict,
    gmm_results: Dict,
    per_frame: pd.DataFrame,
) -> str:
    """Human-readable analysis summary."""
    lines = []
    lines.append("=" * 72)
    lines.append("MULTIVARIATE TRUST ANALYSIS -- SUMMARY")
    lines.append("=" * 72)

    lines.append(f"\nBaseline: {baseline['method']}, d={baseline['d']}, "
                 f"n_nominal={baseline['n_nominal_frames']}")
    lines.append(f"Metrics: {', '.join(baseline['metrics'])}")

    lines.append("\n--- Covariance eigenanalysis ---")
    evr = baseline["explained_variance_ratio"]
    for i, (ev, ratio) in enumerate(zip(baseline["eigenvalues"], evr)):
        lines.append(f"  PC{i+1}: eigenvalue={ev:.6f}  explained={ratio:.1%}")
    lines.append(f"  Top-2 PCs explain {sum(evr[:2]):.1%} of variance")

    lines.append("\n--- Correlation matrix (off-diagonal highlights) ---")
    corr = np.array(baseline["correlation"])
    metrics = baseline["metrics"]
    for i in range(len(metrics)):
        for j in range(i + 1, len(metrics)):
            r = corr[i, j]
            if abs(r) > 0.3:
                lines.append(f"  {metrics[i]} <-> {metrics[j]}: r={r:.3f}")

    nom = per_frame[(per_frame["phenomenon"] == "base") & (per_frame["level"] == 0)]
    stress = per_frame[(per_frame["phenomenon"] != "base") | (per_frame["level"] != 0)]
    lines.append("\n--- Mahalanobis distance summary ---")
    lines.append(f"  Nominal:  mean={nom['D_M'].mean():.3f}  "
                 f"median={nom['D_M'].median():.3f}  p95={nom['D_M'].quantile(0.95):.3f}")
    lines.append(f"  Stress:   mean={stress['D_M'].mean():.3f}  "
                 f"median={stress['D_M'].median():.3f}  p95={stress['D_M'].quantile(0.95):.3f}")

    lines.append(f"\n  Diagonal (current-system analogue):")
    lines.append(f"  Nominal:  mean={nom['diag_D'].mean():.3f}  "
                 f"median={nom['diag_D'].median():.3f}")
    lines.append(f"  Stress:   mean={stress['diag_D'].mean():.3f}  "
                 f"median={stress['diag_D'].median():.3f}")

    lines.append("\n--- Rank correlation: D_M vs trust_curve_replica (per run) ---")
    if "existing_trust_curve" in run_comparison.columns:
        valid = run_comparison.dropna(subset=["existing_trust_curve"])
        if len(valid) > 2:
            rho, pval = spearmanr(valid["D_M_mean"], valid["existing_trust_curve"])
            lines.append(f"  Spearman(D_M_mean, existing_trust_curve) = {rho:.4f}  p={pval:.2e}")
    rho_diag, p_diag = spearmanr(run_comparison["D_M_mean"], run_comparison["trust_curve_mean"])
    lines.append(f"  Spearman(D_M_mean, trust_curve_replica_mean) = {rho_diag:.4f}  p={p_diag:.2e}")

    lines.append("\n--- Stress detection (ROC / PR) ---")
    for col, res in roc_pr.items():
        if isinstance(res, dict) and "auc_roc" in res:
            lines.append(f"  {col:25s}  AUC-ROC={res['auc_roc']:.4f}  AUC-PR={res['auc_pr']:.4f}")

    lines.append("\n--- GMM model selection (BIC) ---")
    for k, comp in sorted(gmm_results["components"].items(), key=lambda x: int(x[0])):
        lines.append(f"  K={comp['k']}:  BIC={comp['bic']:.1f}  AIC={comp['aic']:.1f}  "
                     f"converged={comp['converged']}")
    lines.append(f"  Best K by BIC: {gmm_results['best_k']}")

    if gmm_results["best_k"] > 1:
        best = gmm_results["components"][gmm_results["best_k"]]
        lines.append(f"  Component weights: {[f'{w:.3f}' for w in best['weights']]}")

    lines.append("\n--- Chi-squared calibration (nominal frames) ---")
    p_vals = nom["p_chi2"].values
    for alpha in [0.10, 0.05, 0.01]:
        rate = float(np.mean(p_vals < alpha))
        lines.append(f"  Fraction with p < {alpha:.2f}: {rate:.3f}  "
                     f"(expected under Gaussian: {alpha:.2f})")

    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Multivariate trust analysis: covariance, Mahalanobis, GMM"
    )
    ap.add_argument("--all_runs_csv", required=True,
                    help="camera_all_runs.csv with per-frame raw metrics")
    ap.add_argument("--trust_by_run", default="",
                    help="camera_trust_curve_by_run.csv (existing diagonal trust)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cov_method", default="ledoit_wolf",
                    choices=["ledoit_wolf", "mcd"],
                    help="Covariance estimator (default: ledoit_wolf)")
    ap.add_argument("--max_k", type=int, default=3,
                    help="Max GMM components to try")
    ap.add_argument("--gmm_cov", default="full",
                    choices=["full", "tied", "diag", "spherical"])
    ap.add_argument("--require_boat", action="store_true", default=True,
                    help="Filter to frames with boat detection (default: True)")
    ap.add_argument("--no_require_boat", dest="require_boat", action="store_false")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = list(TRUST_METRICS)
    print(f"Loading {args.all_runs_csv} ...")
    df, nominal, stress = load_and_prepare(
        args.all_runs_csv, metrics, require_boat=args.require_boat,
    )
    print(f"  Total frames: {len(df)}  nominal: {len(nominal)}  stress: {len(stress)}")
    if len(nominal) < 20:
        raise SystemExit(f"Too few nominal frames ({len(nominal)}) for robust estimation")

    # --- 1. Robust baseline ---
    print("Computing robust covariance baseline ...")
    baseline = compute_robust_baseline(nominal, metrics, method=args.cov_method)
    mu = np.array(baseline["mu"])
    Sigma = np.array(baseline["covariance"])
    med = np.array(baseline["median"])
    iqr = np.array(baseline["iqr"])

    with open(out_dir / "multivariate_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"  Saved multivariate_baseline.json")

    # --- 2. Per-frame Mahalanobis ---
    print("Computing per-frame Mahalanobis distances ...")
    D_M, p_chi2_vals = compute_mahalanobis(df, metrics, mu, Sigma)
    diag_D = compute_diagonal_distance(df, metrics, med, iqr)
    trust_replica = compute_per_frame_trust_curve(
        df, metrics, med, iqr, METRIC_POLARITY, DEFAULT_WEIGHTS,
    )

    per_frame = df[["phenomenon", "level", "run_id", "ros_time"]].copy()
    per_frame["D_M"] = D_M
    per_frame["D_M_sq"] = D_M ** 2
    per_frame["p_chi2"] = p_chi2_vals
    per_frame["diag_D"] = diag_D
    per_frame["trust_curve_replica"] = trust_replica

    # --- 3. GMM ---
    print(f"Fitting GMM (K=1..{args.max_k}, cov={args.gmm_cov}) ...")
    gmm_results = fit_gmm(nominal, metrics, max_k=args.max_k,
                          covariance_type=args.gmm_cov)
    with open(out_dir / "gmm_results.json", "w") as f:
        json.dump(gmm_results, f, indent=2)
    print(f"  Best K={gmm_results['best_k']}  Saved gmm_results.json")

    log_lik, posteriors = score_gmm(
        df, nominal, metrics, best_k=gmm_results["best_k"],
        covariance_type=args.gmm_cov,
    )
    per_frame["gmm_loglik"] = log_lik
    for c in range(posteriors.shape[1]):
        per_frame[f"gmm_post_c{c}"] = posteriors[:, c]

    per_frame.to_csv(out_dir / "per_frame_scores.csv", index=False)
    print(f"  Saved per_frame_scores.csv ({len(per_frame)} rows)")

    gmm_frame = per_frame[["phenomenon", "level", "run_id", "ros_time",
                            "gmm_loglik"]].copy()
    for c in range(posteriors.shape[1]):
        gmm_frame[f"gmm_post_c{c}"] = posteriors[:, c]
    gmm_frame.to_csv(out_dir / "per_frame_gmm.csv", index=False)

    # --- 4. Run-level comparison ---
    print("Computing per-run comparison ...")
    run_comparison = compare_with_trust(per_frame, args.trust_by_run)
    run_comparison.to_csv(out_dir / "per_run_comparison.csv", index=False)
    print(f"  Saved per_run_comparison.csv ({len(run_comparison)} runs)")

    # --- 5. ROC / PR ---
    print("Computing ROC / PR ...")
    roc_pr = compute_roc_pr(per_frame)
    with open(out_dir / "roc_pr_results.json", "w") as f:
        json.dump(roc_pr, f, indent=2)
    print(f"  Saved roc_pr_results.json")

    # --- 6. Threshold calibration ---
    print("Computing threshold calibration ...")
    calib = calibrate_thresholds(
        per_frame,
        score_cols=["D_M", "diag_D"],
    )
    calib.to_csv(out_dir / "threshold_calibration.csv", index=False)
    print(f"  Saved threshold_calibration.csv")

    # --- 7. Summary ---
    summary = generate_summary(baseline, run_comparison, roc_pr,
                               gmm_results, per_frame)
    with open(out_dir / "analysis_summary.txt", "w") as f:
        f.write(summary)
    print(f"\n{summary}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
