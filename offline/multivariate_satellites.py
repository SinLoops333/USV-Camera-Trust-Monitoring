#!/usr/bin/env python3
"""
Multivariate satellite analyses around the directional trust curve.

Four complementary diagnostics that use multivariate methods to validate,
contextualize, and augment the existing trust_curve -- without replacing it.

  1. Agreement layer        (trust curve vs MV distance concordance)
  2. Full telemetry vs Trust6 comparison (PCA / covariance / AUC)
  3. Feature-selection audit (LOO ablation + add-one increments)
  4. Pairwise ellipse plots (2D nominal ellipses + stress scatter)

Usage:
    python multivariate_satellites.py \
        --all_runs_csv    data/camera_all_runs.csv \
        --per_frame_csv   outputs/multivariate_analysis/per_frame_scores.csv \
        --baseline_json   outputs/multivariate_analysis/multivariate_baseline.json \
        --feature_csv     outputs/feature_importance.csv \
        --out_dir         outputs/mv_satellites
"""
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

# ── Constants (mirror multivariate_trust_analysis.py) ─────────────────────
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

DEFAULT_WEIGHTS = {m: 1.0 for m in TRUST_METRICS}

IQR_FLOOR = 0.02
CURVE_KAPPA = 2.50
BOAT_CONF_MIN = 0.05
BOAT_DET_MIN = 0.0
BOAT_IOU_MIN = 0.01

EXCLUDE_FROM_FULL = {"phenomenon", "level", "run_id", "source_path",
                     "ros_time", "img_w", "img_h", "shore_valid", "shore_y"}

PAIRWISE_PAIRS = [
    ("boat_best_conf", "boat_track_iou_prev"),
    ("shore_std_ema", "mask_flip_frac"),
    ("mask_iou_prev", "water_edge_density"),
]


# ── Helpers ───────────────────────────────────────────────────────────────

def _load_all_runs(csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load camera_all_runs, boat-gate, split nominal / stress."""
    df = pd.read_csv(csv_path)
    for m in TRUST_METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    boat_gated = {"boat_best_conf", "boat_track_iou_prev"}
    df = df[
        (df["det_boat"].fillna(0) > BOAT_DET_MIN)
        & (df["boat_best_conf"].fillna(0) >= BOAT_CONF_MIN)
        & (df["boat_track_iou_prev"].fillna(0) > BOAT_IOU_MIN)
    ].copy()
    df = df.dropna(subset=TRUST_METRICS).reset_index(drop=True)
    nom = df[(df["phenomenon"] == "base") & (df["level"] == 0)]
    stress = df[(df["phenomenon"] != "base") | (df["level"] != 0)]
    return df, nom, stress


def _trust_curve_replica(X, med, iqr, metrics):
    """Vectorised trust-curve replica on (N, d) array."""
    z = (X - med) / iqr
    bad = np.zeros_like(z)
    for i, m in enumerate(metrics):
        p = METRIC_POLARITY.get(m, 0)
        if p == 1:
            bad[:, i] = np.maximum(0.0, -z[:, i])
        elif p == -1:
            bad[:, i] = np.maximum(0.0, z[:, i])
        else:
            bad[:, i] = np.abs(z[:, i])
    w = np.array([DEFAULT_WEIGHTS.get(m, 1.0) for m in metrics])
    return np.exp(-(bad @ (w / w.sum())) / CURVE_KAPPA)


def _stress_auc(labels, scores, higher_is_worse=True):
    """AUC-ROC for binary stress detection; returns NaN on degenerate input."""
    if higher_is_worse:
        vals = scores
    else:
        vals = -scores
    mask = np.isfinite(vals)
    v, lab = vals[mask], labels[mask]
    if lab.sum() == 0 or lab.sum() == len(lab) or len(lab) < 10:
        return float("nan")
    return float(roc_auc_score(lab, v))


def _mahalanobis(X, mu, Sigma):
    Sigma_inv = np.linalg.inv(Sigma)
    diff = X - mu
    D_sq = np.einsum("ij,jk,ik->i", diff, Sigma_inv, diff)
    return np.sqrt(np.maximum(D_sq, 0.0))


# ═══════════════════════════════════════════════════════════════════════════
# 1. AGREEMENT LAYER
# ═══════════════════════════════════════════════════════════════════════════

def agreement_layer(per_frame: pd.DataFrame, out_dir: Path):
    """Case A/B/C contingency between trust_curve and MV anomaly flags."""
    print("\n=== 1. Agreement Layer ===")

    nom = per_frame[(per_frame["phenomenon"] == "base") & (per_frame["level"] == 0)]

    # Thresholds: nominal p5 for trust curve, nominal p95 for D_M
    tau_curve = float(nom["trust_curve_replica"].quantile(0.05))
    tau_dm = float(nom["D_M"].quantile(0.95))
    alpha_chi2 = 0.05

    per_frame = per_frame.copy()
    per_frame["trust_low"] = per_frame["trust_curve_replica"] < tau_curve
    per_frame["mv_anomaly"] = (per_frame["D_M"] > tau_dm)

    per_frame["case"] = "D_neither"
    per_frame.loc[per_frame["trust_low"] & per_frame["mv_anomaly"], "case"] = "A_both_fire"
    per_frame.loc[per_frame["trust_low"] & ~per_frame["mv_anomaly"], "case"] = "B_trust_only"
    per_frame.loc[~per_frame["trust_low"] & per_frame["mv_anomaly"], "case"] = "C_mv_only"

    case_order = ["A_both_fire", "B_trust_only", "C_mv_only", "D_neither"]

    # ── Pooled counts ─────────────────────────────────────────────────────
    pooled = per_frame["case"].value_counts().reindex(case_order, fill_value=0)
    pooled_pct = (pooled / len(per_frame) * 100).round(2)

    rows = []
    for c in case_order:
        rows.append({"case": c, "count": int(pooled[c]),
                      "pct": float(pooled_pct[c])})
    pooled_df = pd.DataFrame(rows)
    pooled_df.to_csv(out_dir / "agreement_pooled.csv", index=False)

    # ── Per-phenomenon breakdown ──────────────────────────────────────────
    phenom_rows = []
    for (ph, lv), grp in per_frame.groupby(["phenomenon", "level"]):
        cts = grp["case"].value_counts().reindex(case_order, fill_value=0)
        n = len(grp)
        for c in case_order:
            phenom_rows.append({
                "phenomenon": ph, "level": int(lv), "case": c,
                "count": int(cts[c]),
                "pct": round(float(cts[c]) / n * 100, 2) if n else 0.0,
                "n_frames": n,
            })
    phenom_df = pd.DataFrame(phenom_rows)
    phenom_df.to_csv(out_dir / "agreement_by_phenomenon.csv", index=False)

    # ── Stress-only subset table ──────────────────────────────────────────
    stress = per_frame[(per_frame["phenomenon"] != "base") | (per_frame["level"] != 0)]
    stress_pooled = stress["case"].value_counts().reindex(case_order, fill_value=0)
    stress_pct = (stress_pooled / len(stress) * 100).round(2) if len(stress) else stress_pooled

    # ── Example trajectories (top 3 runs with most A+B+C events) ────────
    stress_events = per_frame[per_frame["case"] != "D_neither"]
    top_runs = (stress_events.groupby("run_id").size()
                .sort_values(ascending=False).head(3).index.tolist())
    for rid in top_runs:
        sub = per_frame[per_frame["run_id"] == rid].sort_values("ros_time")
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        t = sub["ros_time"] - sub["ros_time"].iloc[0]
        axes[0].plot(t, sub["trust_curve_replica"], "b-", lw=0.8, label="trust_curve")
        axes[0].axhline(tau_curve, color="b", ls="--", lw=0.6, alpha=0.5)
        axes[0].set_ylabel("trust_curve")
        axes[0].legend(fontsize=7, loc="lower left")
        axes[1].plot(t, sub["D_M"], "r-", lw=0.8, label="D_M")
        axes[1].axhline(tau_dm, color="r", ls="--", lw=0.6, alpha=0.5)
        axes[1].set_ylabel("D_M")
        axes[1].set_xlabel("time (s)")
        axes[1].legend(fontsize=7, loc="upper left")
        for ax in axes:
            for _, row in sub[sub["case"] == "A_both_fire"].iterrows():
                tt = row["ros_time"] - sub["ros_time"].iloc[0]
                ax.axvspan(tt - 0.3, tt + 0.3, color="red", alpha=0.08)
            for _, row in sub[sub["case"] == "C_mv_only"].iterrows():
                tt = row["ros_time"] - sub["ros_time"].iloc[0]
                ax.axvspan(tt - 0.3, tt + 0.3, color="orange", alpha=0.08)
        fig.suptitle(f"Agreement trace: {rid}", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / f"agreement_trace_{rid}.png", dpi=150)
        plt.close(fig)

    # ── Stacked bar chart per phenomenon ──────────────────────────────────
    pivot = phenom_df.pivot_table(
        index=["phenomenon", "level"], columns="case",
        values="count", fill_value=0,
    ).reindex(columns=case_order)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels_x = [f"{ph}_{lv}" for ph, lv in pivot.index]
    bottom = np.zeros(len(labels_x))
    colors = {"A_both_fire": "#d62728", "B_trust_only": "#1f77b4",
              "C_mv_only": "#ff7f0e", "D_neither": "#aec7e8"}
    for c in case_order:
        vals = pivot[c].values.astype(float)
        ax.bar(labels_x, vals, bottom=bottom, label=c, color=colors[c])
        bottom += vals
    ax.set_ylabel("Frame count")
    ax.set_xlabel("Phenomenon / level")
    ax.legend(fontsize=7)
    ax.set_title("Agreement cases by phenomenon")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "agreement_stacked_bar.png", dpi=150)
    plt.close(fig)

    # ── Summary text ──────────────────────────────────────────────────────
    lines = [
        "Agreement Layer Summary",
        "=" * 50,
        f"Thresholds:  trust_curve < {tau_curve:.4f}  |  D_M > {tau_dm:.4f}",
        f"Total frames: {len(per_frame)}",
        "",
        "Pooled counts:",
        pooled_df.to_string(index=False),
        "",
        "Stress-only counts:",
    ]
    for c in case_order:
        lines.append(f"  {c}: {int(stress_pooled[c])}  ({float(stress_pct[c]):.1f}%)")
    lines.append(f"\nTop example runs: {top_runs}")
    summary = "\n".join(lines)
    (out_dir / "agreement_summary.txt").write_text(summary)
    print(summary)
    return per_frame


# ═══════════════════════════════════════════════════════════════════════════
# 2. FULL TELEMETRY vs TRUST-6 COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def full_vs_trust6(all_runs: pd.DataFrame, nom: pd.DataFrame,
                   stress: pd.DataFrame, out_dir: Path):
    """PCA, correlation, and stress-AUC comparison between Trust6 and full telemetry."""
    print("\n=== 2. Full Telemetry vs Trust6 ===")

    # Determine numeric columns for full view
    all_numeric = [c for c in all_runs.columns
                   if c not in EXCLUDE_FROM_FULL
                   and pd.api.types.is_numeric_dtype(all_runs[c])]
    full_cols = sorted([c for c in all_numeric if all_runs[c].notna().mean() > 0.5])

    labels = ((all_runs["phenomenon"] != "base") |
              (all_runs["level"] != 0)).astype(int).values

    results = {}
    for view_name, cols in [("Trust6", list(TRUST_METRICS)), ("FullNumeric", full_cols)]:
        X_all = all_runs[cols].fillna(0).values
        X_nom = nom[cols].fillna(0).values

        est = LedoitWolf().fit(X_nom)
        mu = est.location_
        Sigma = est.covariance_

        diag_var = np.diag(Sigma)
        safe_std = np.sqrt(np.maximum(diag_var, 1e-30))
        corr = Sigma / np.outer(safe_std, safe_std)

        evals, evecs = np.linalg.eigh(Sigma)
        idx = np.argsort(evals)[::-1]
        evals = evals[idx]
        evecs = evecs[:, idx]
        evr = evals / evals.sum()

        D_M = _mahalanobis(X_all, mu, Sigma)
        auc_dm = _stress_auc(labels, D_M, higher_is_worse=True)

        # PCA-based anomaly: top-k PC projection distance
        auc_pcs = {}
        for k in [1, 2, 3, min(5, len(cols))]:
            if k > len(cols):
                continue
            V_k = evecs[:, :k]
            proj = (X_all - mu) @ V_k
            proj_dist = np.sqrt(np.sum(proj ** 2, axis=1))
            auc_pcs[f"PC1-{k}"] = _stress_auc(labels, proj_dist, True)

        results[view_name] = {
            "cols": cols, "d": len(cols),
            "correlation": corr, "eigenvalues": evals, "evr": evr,
            "loadings": evecs, "auc_D_M": auc_dm, "auc_pcs": auc_pcs,
        }

    # ── Correlation heatmaps ──────────────────────────────────────────────
    for view_name, info in results.items():
        cols = info["cols"]
        corr = info["correlation"]
        fig, ax = plt.subplots(figsize=(max(6, len(cols) * 0.5),
                                        max(5, len(cols) * 0.45)))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        short_labels = [c.replace("boat_", "b_").replace("mask_", "m_")
                        .replace("water_", "w_").replace("shore_", "sh_")
                        for c in cols]
        ax.set_xticklabels(short_labels, rotation=60, ha="right", fontsize=6)
        ax.set_yticklabels(short_labels, fontsize=6)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"Correlation: {view_name} (d={len(cols)})", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"corr_heatmap_{view_name}.png", dpi=150)
        plt.close(fig)

    # ── Scree plots ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (view_name, info) in zip(axes, results.items()):
        ev = info["evr"]
        n_show = min(15, len(ev))
        ax.bar(range(n_show), ev[:n_show] * 100, color="#1f77b4")
        ax.plot(range(n_show), np.cumsum(ev[:n_show]) * 100, "ro-", ms=4)
        ax.set_xlabel("PC index")
        ax.set_ylabel("% variance")
        ax.set_title(f"{view_name} (d={info['d']})", fontsize=9)
        ax.set_ylim(0, 105)
    fig.suptitle("PCA scree comparison", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "scree_comparison.png", dpi=150)
    plt.close(fig)

    # ── AUC comparison table ──────────────────────────────────────────────
    auc_rows = []
    for view_name, info in results.items():
        auc_rows.append({"view": view_name, "score": "D_M",
                         "AUC_ROC": info["auc_D_M"]})
        for pc_name, auc_val in info["auc_pcs"].items():
            auc_rows.append({"view": view_name, "score": pc_name,
                             "AUC_ROC": auc_val})

    # Trust curve reference
    med_nom = nom[TRUST_METRICS].median().values
    iqr_nom = np.maximum(
        nom[TRUST_METRICS].quantile(0.75).values -
        nom[TRUST_METRICS].quantile(0.25).values,
        IQR_FLOOR,
    )
    tc = _trust_curve_replica(all_runs[TRUST_METRICS].fillna(0).values,
                              med_nom, iqr_nom, TRUST_METRICS)
    auc_tc = _stress_auc(labels, tc, higher_is_worse=False)
    auc_rows.append({"view": "Trust6", "score": "trust_curve_replica",
                     "AUC_ROC": auc_tc})

    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(out_dir / "full_vs_trust6_auc.csv", index=False)

    # ── Loading table for Trust6 PCs ──────────────────────────────────────
    t6 = results["Trust6"]
    load_rows = []
    for pc_i in range(min(6, t6["d"])):
        row = {"PC": f"PC{pc_i+1}",
               "eigenvalue": float(t6["eigenvalues"][pc_i]),
               "var_pct": float(t6["evr"][pc_i] * 100)}
        for j, m in enumerate(t6["cols"]):
            row[m] = float(t6["loadings"][j, pc_i])
        load_rows.append(row)
    load_df = pd.DataFrame(load_rows)
    load_df.to_csv(out_dir / "trust6_pc_loadings.csv", index=False)

    # ── Summary text ──────────────────────────────────────────────────────
    lines = [
        "Full Telemetry vs Trust6 Comparison",
        "=" * 50,
    ]
    for vn, info in results.items():
        evr = info["evr"]
        lines.append(f"\n{vn} (d={info['d']}):")
        lines.append(f"  Top-2 PCs: {sum(evr[:2]) * 100:.1f}% variance")
        lines.append(f"  Top-5 PCs: {sum(evr[:5]) * 100:.1f}% variance")
        lines.append(f"  AUC(D_M): {info['auc_D_M']:.4f}")
    lines.append(f"\nTrust curve replica AUC: {auc_tc:.4f}")
    lines.append(f"\nFull AUC table saved to full_vs_trust6_auc.csv")
    summary = "\n".join(lines)
    (out_dir / "full_vs_trust6_summary.txt").write_text(summary)
    print(summary)


# ═══════════════════════════════════════════════════════════════════════════
# 3. FEATURE-SELECTION AUDIT
# ═══════════════════════════════════════════════════════════════════════════

def feature_selection_audit(all_runs: pd.DataFrame, nom: pd.DataFrame,
                            stress: pd.DataFrame, feature_csv: str,
                            out_dir: Path):
    """LOO ablation on Trust6 + add-one-feature increments from omitted telemetry."""
    print("\n=== 3. Feature-Selection Audit ===")

    labels = ((all_runs["phenomenon"] != "base") |
              (all_runs["level"] != 0)).astype(int).values

    # Baseline: full Trust6
    med_base = nom[TRUST_METRICS].median().values
    iqr_base = np.maximum(
        nom[TRUST_METRICS].quantile(0.75).values -
        nom[TRUST_METRICS].quantile(0.25).values,
        IQR_FLOOR,
    )
    tc_base = _trust_curve_replica(
        all_runs[TRUST_METRICS].fillna(0).values,
        med_base, iqr_base, TRUST_METRICS,
    )
    auc_base = _stress_auc(labels, tc_base, higher_is_worse=False)

    # Mahalanobis baseline
    X_nom = nom[TRUST_METRICS].values
    X_all = all_runs[TRUST_METRICS].fillna(0).values
    est = LedoitWolf().fit(X_nom)
    D_base = _mahalanobis(X_all, est.location_, est.covariance_)
    auc_dm_base = _stress_auc(labels, D_base, higher_is_worse=True)

    # ── LOO ablation ──────────────────────────────────────────────────────
    loo_rows = []
    for drop_metric in TRUST_METRICS:
        subset = [m for m in TRUST_METRICS if m != drop_metric]
        med_sub = nom[subset].median().values
        iqr_sub = np.maximum(
            nom[subset].quantile(0.75).values -
            nom[subset].quantile(0.25).values,
            IQR_FLOOR,
        )
        tc_sub = _trust_curve_replica(
            all_runs[subset].fillna(0).values,
            med_sub, iqr_sub, subset,
        )
        auc_loo = _stress_auc(labels, tc_sub, higher_is_worse=False)

        X_nom_sub = nom[subset].values
        X_all_sub = all_runs[subset].fillna(0).values
        est_sub = LedoitWolf().fit(X_nom_sub)
        D_sub = _mahalanobis(X_all_sub, est_sub.location_, est_sub.covariance_)
        auc_dm_loo = _stress_auc(labels, D_sub, higher_is_worse=True)

        loo_rows.append({
            "dropped_metric": drop_metric,
            "polarity": METRIC_POLARITY[drop_metric],
            "AUC_curve_LOO": auc_loo,
            "delta_AUC_curve": auc_loo - auc_base,
            "AUC_DM_LOO": auc_dm_loo,
            "delta_AUC_DM": auc_dm_loo - auc_dm_base,
        })
    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_csv(out_dir / "loo_ablation.csv", index=False)

    # ── Pairwise correlation among Trust6 ─────────────────────────────────
    corr6 = nom[TRUST_METRICS].corr()
    corr6.to_csv(out_dir / "trust6_pairwise_corr.csv")

    # ── Add-one-feature increments ────────────────────────────────────────
    candidate_cols = [c for c in all_runs.columns
                      if c not in set(TRUST_METRICS) | EXCLUDE_FROM_FULL
                      and pd.api.types.is_numeric_dtype(all_runs[c])
                      and all_runs[c].notna().mean() > 0.5]

    # Pre-compute base eigenstructure for delta comparisons
    base_evals = np.linalg.eigvalsh(est.covariance_)[::-1]
    base_top1_evr = float(base_evals[0] / base_evals.sum())

    add_rows = []
    for add_col in candidate_cols:
        augmented = list(TRUST_METRICS) + [add_col]
        X_nom_aug = nom[augmented].fillna(0).values
        X_all_aug = all_runs[augmented].fillna(0).values
        try:
            est_aug = LedoitWolf().fit(X_nom_aug)
        except Exception:
            continue
        D_aug = _mahalanobis(X_all_aug, est_aug.location_, est_aug.covariance_)
        auc_aug = _stress_auc(labels, D_aug, higher_is_worse=True)

        evals_aug = np.linalg.eigvalsh(est_aug.covariance_)[::-1]
        evr_aug = evals_aug / evals_aug.sum()

        max_corr_t6 = max(abs(nom[add_col].corr(nom[m])) for m in TRUST_METRICS
                          if nom[add_col].notna().sum() > 5 and nom[m].notna().sum() > 5)

        add_rows.append({
            "added_feature": add_col,
            "AUC_DM_augmented": auc_aug,
            "delta_AUC_DM": auc_aug - auc_dm_base,
            "top1_evr_augmented": float(evr_aug[0]) * 100,
            "max_abs_corr_to_trust6": max_corr_t6,
        })
    add_df = pd.DataFrame(add_rows).sort_values("delta_AUC_DM", ascending=False)
    add_df.to_csv(out_dir / "add_one_feature.csv", index=False)

    # ── Tie to RF feature importance ──────────────────────────────────────
    if feature_csv and os.path.isfile(feature_csv):
        fi = pd.read_csv(feature_csv)
        fi = fi.rename(columns={fi.columns[0]: "feature", fi.columns[1]: "importance"})
        in_trust6 = fi["feature"].isin(TRUST_METRICS)
        fi["in_trust6"] = in_trust6
        fi.to_csv(out_dir / "feature_importance_annotated.csv", index=False)

        # Bar chart
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#1f77b4" if t else "#aec7e8" for t in fi["in_trust6"]]
        ax.barh(range(len(fi)), fi["importance"].values, color=colors)
        ax.set_yticks(range(len(fi)))
        ax.set_yticklabels(fi["feature"].values, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("RF importance")
        ax.set_title("Feature importance (blue = Trust6 member)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importance_bar.png", dpi=150)
        plt.close(fig)

    # ── LOO bar chart ─────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(loo_df))
    ax.bar(x, loo_df["delta_AUC_curve"].values, color="#d62728", alpha=0.8,
           label="delta AUC (curve)")
    ax.bar([i + 0.3 for i in x], loo_df["delta_AUC_DM"].values, width=0.3,
           color="#ff7f0e", alpha=0.8, label="delta AUC (D_M)")
    ax.set_xticks(x)
    ax.set_xticklabels(loo_df["dropped_metric"].values, rotation=45,
                       ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("delta AUC-ROC vs baseline")
    ax.set_title("Leave-one-out ablation", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "loo_ablation_bar.png", dpi=150)
    plt.close(fig)

    # ── Summary ───────────────────────────────────────────────────────────
    lines = [
        "Feature-Selection Audit",
        "=" * 50,
        f"Baseline AUC (trust_curve): {auc_base:.4f}",
        f"Baseline AUC (D_M):         {auc_dm_base:.4f}",
        "",
        "LOO ablation (dropping one Trust6 metric):",
        loo_df.to_string(index=False),
        "",
        f"Add-one-feature increments (top 5 by delta AUC D_M):",
        add_df.head(5).to_string(index=False),
        "",
        "Trust6 pairwise correlations (nominal):",
        corr6.round(4).to_string(),
    ]
    summary = "\n".join(lines)
    (out_dir / "feature_audit_summary.txt").write_text(summary)
    print(summary)


# ═══════════════════════════════════════════════════════════════════════════
# 4. PAIRWISE ELLIPSE FIGURES
# ═══════════════════════════════════════════════════════════════════════════

def pairwise_ellipses(all_runs: pd.DataFrame, nom: pd.DataFrame,
                      stress: pd.DataFrame, out_dir: Path):
    """2D nominal ellipses + stress scatter for key metric pairs."""
    print("\n=== 4. Pairwise Ellipse Figures ===")

    from matplotlib.patches import Ellipse

    summary_rows = []

    for m_x, m_y in PAIRWISE_PAIRS:
        cols2 = [m_x, m_y]
        X_nom = nom[cols2].dropna().values
        X_stress = stress[cols2].dropna().values
        if len(X_nom) < 10:
            print(f"  Skipping {m_x} x {m_y}: too few nominal frames")
            continue

        est2 = LedoitWolf().fit(X_nom)
        mu2 = est2.location_
        Sigma2 = est2.covariance_

        evals2, evecs2 = np.linalg.eigh(Sigma2)
        idx2 = np.argsort(evals2)[::-1]
        evals2, evecs2 = evals2[idx2], evecs2[:, idx2]
        angle = np.degrees(np.arctan2(evecs2[1, 0], evecs2[0, 0]))

        # chi2(2) 95% quantile
        chi2_95 = chi2.ppf(0.95, df=2)
        width = 2 * np.sqrt(evals2[0] * chi2_95)
        height = 2 * np.sqrt(evals2[1] * chi2_95)

        # 2D Mahalanobis
        D2_nom = _mahalanobis(X_nom, mu2, Sigma2)
        D2_stress = _mahalanobis(X_stress, mu2, Sigma2)
        frac_nom_outside = float(np.mean(D2_nom > np.sqrt(chi2_95)))
        frac_stress_outside = float(np.mean(D2_stress > np.sqrt(chi2_95)))

        summary_rows.append({
            "pair": f"{m_x} x {m_y}",
            "corr_nominal": float(np.corrcoef(X_nom[:, 0], X_nom[:, 1])[0, 1]),
            "frac_nom_outside_95": round(frac_nom_outside, 4),
            "frac_stress_outside_95": round(frac_stress_outside, 4),
            "D2_stress_mean": round(float(D2_stress.mean()), 3),
            "D2_stress_p95": round(float(np.percentile(D2_stress, 95)), 3),
        })

        # ── Scatter + ellipse ─────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(X_nom[:, 0], X_nom[:, 1], s=8, alpha=0.4, c="#1f77b4",
                   label="nominal", zorder=2)

        # Color stress by phenomenon
        stress_df = stress[cols2 + ["phenomenon"]].dropna(subset=cols2)
        phenomena = stress_df["phenomenon"].unique()
        cmap = plt.cm.Set1
        for i, ph in enumerate(phenomena):
            mask = stress_df["phenomenon"] == ph
            ax.scatter(stress_df.loc[mask, m_x], stress_df.loc[mask, m_y],
                       s=12, alpha=0.5, c=[cmap(i)],
                       label=ph, zorder=3, marker="x")

        ell = Ellipse(xy=mu2, width=width, height=height, angle=angle,
                      fill=False, edgecolor="black", lw=1.5, ls="--",
                      label="95% nominal", zorder=4)
        ax.add_patch(ell)
        ax.plot(*mu2, "k+", ms=10, mew=2, zorder=5)

        ax.set_xlabel(m_x, fontsize=8)
        ax.set_ylabel(m_y, fontsize=8)
        ax.set_title(f"Pairwise: {m_x} vs {m_y}", fontsize=9)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        safe_name = f"{m_x}_vs_{m_y}".replace("/", "_")
        fig.savefig(out_dir / f"pair_ellipse_{safe_name}.png", dpi=150)
        plt.close(fig)

    pair_df = pd.DataFrame(summary_rows)
    pair_df.to_csv(out_dir / "pairwise_ellipse_stats.csv", index=False)

    lines = [
        "Pairwise Ellipse Summary",
        "=" * 50,
        pair_df.to_string(index=False),
    ]
    summary = "\n".join(lines)
    (out_dir / "pairwise_ellipse_summary.txt").write_text(summary)
    print(summary)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Multivariate satellite analyses for trust validation")
    ap.add_argument("--all_runs_csv", required=True)
    ap.add_argument("--per_frame_csv", required=True)
    ap.add_argument("--baseline_json", default="")
    ap.add_argument("--feature_csv", default="")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    all_runs, nom, stress = _load_all_runs(args.all_runs_csv)
    per_frame = pd.read_csv(args.per_frame_csv)
    print(f"  all_runs: {len(all_runs)} frames  "
          f"(nominal: {len(nom)}, stress: {len(stress)})")
    print(f"  per_frame_scores: {len(per_frame)} frames")

    # 1. Agreement layer
    agreement_layer(per_frame, out_dir)

    # 2. Full vs Trust6
    full_vs_trust6(all_runs, nom, stress, out_dir)

    # 3. Feature-selection audit
    feature_selection_audit(all_runs, nom, stress, args.feature_csv, out_dir)

    # 4. Pairwise ellipses
    pairwise_ellipses(all_runs, nom, stress, out_dir)

    print(f"\nAll satellite outputs in: {out_dir}")


if __name__ == "__main__":
    main()
