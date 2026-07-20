#!/usr/bin/env python3
"""Offline evaluation / calibration-prep for a trained v3 reliability checkpoint.

READ-ONLY w.r.t. the active runtime. Does not write any active operating
point, does not change paired_stack, does not overwrite v2 artifacts.
Emits tables/plots/findings inside
``<run_dir>/offline_evaluation_calibration_prep/`` only.

Usage:

    PYTHONPATH=camera_phase3_restart python3 \
      camera_phase3_restart/scripts/eval_v3_checkpoint_offline.py \
      --run-dir camera_phase3_restart/outputs/phase5_reliability/run_v3_enriched_v1_20260420
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.common import load_config, resolve_path, set_seed  # noqa: E402
from training.config_utils import merge_paired_stack_paths  # noqa: E402
from training.dataset import load_manifest_rows, split_rows_by_bag  # noqa: E402
from training.dataset_reliability import (  # noqa: E402
    PairedReliabilityDataset,
    filter_rows_with_labels,
    load_reliability_labels,
)
from training.features import handcrafted_fusion_input_dim  # noqa: E402
from training.model import ReliabilityFusionMLP  # noqa: E402
from training.train_reliability import (  # noqa: E402
    classification_metrics,
    collect_val_predictions,
    derived_binary_np,
    evaluate_mc_dropout,
    soft_target_metrics,
    threshold_calibration_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _prf(cm: Dict[str, int]) -> Tuple[float, float, float]:
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def _row_at_threshold(y_true: np.ndarray, y_score: np.ndarray, t: float, tag: str = "") -> Dict[str, Any]:
    y_pred = (y_score >= t).astype(np.int32)
    cm = _confusion(y_true, y_pred)
    p, r, f1 = _prf(cm)
    n = int(y_true.size)
    return {
        "threshold": float(t),
        "tag": tag,
        "tp": cm["tp"],
        "fp": cm["fp"],
        "tn": cm["tn"],
        "fn": cm["fn"],
        "precision": p,
        "recall": r,
        "f1": f1,
        "fraction_accepted": float(y_pred.mean()) if n else 0.0,
        "n": n,
    }


def _write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return
    if fieldnames is None:
        seen: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.append(k)
        fieldnames = seen
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_val_loader(run_dir: str) -> Tuple[DataLoader, List[Dict[str, Any]], Dict[Tuple[str, int], Dict[str, Any]], Dict[str, Any], str, torch.device]:
    cfg_path = os.path.join(run_dir, "config_snapshot.yaml")
    cfg = load_config(cfg_path)
    cfg.setdefault("project_root", _ROOT)
    cfg = merge_paired_stack_paths(cfg)
    root = cfg["project_root"]
    set_seed(int(cfg.get("seed", 42)))
    manifest = resolve_path(root, cfg["proposal_paired_manifest"])
    label_path = resolve_path(root, cfg["label_artifact"])
    label_by_key = load_reliability_labels(label_path)
    all_rows = load_manifest_rows(manifest)
    val_bags = set(cfg.get("val_bags", []))
    _train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    val_rows = filter_rows_with_labels(val_rows, label_by_key)
    bs = int(cfg.get("batch_size", 32))
    val_ds = PairedReliabilityDataset(root, val_rows, label_by_key)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    device = torch.device(cfg.get("device", "cpu"))
    return val_loader, val_rows, label_by_key, cfg, root, device


def load_model(run_dir: str, cfg: Dict[str, Any], ckpt_name: str, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    in_dim = handcrafted_fusion_input_dim()
    model = ReliabilityFusionMLP(
        in_features=in_dim,
        hidden=int(cfg.get("hidden", 64)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)
    ckpt_path = os.path.join(run_dir, ckpt_name)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model_state"])
    ck_meta = {
        "ckpt_name": ckpt_name,
        "ckpt_path": ckpt_path,
        "selection": ck.get("selection"),
        "epoch": ck.get("epoch"),
    }
    return model, ck_meta


def eval_checkpoint(model: torch.nn.Module, loader: DataLoader, device: torch.device, mc_samples: int) -> Dict[str, Any]:
    y_soft, y_score = collect_val_predictions(model, loader, device)
    y_ref = derived_binary_np(y_soft)
    cls = classification_metrics(y_ref, y_score, threshold=0.5)
    cal = threshold_calibration_report(y_ref, y_score)
    soft_m = soft_target_metrics(y_soft, y_score)
    try:
        mc = evaluate_mc_dropout(model, loader, device, n_samples=mc_samples)
    except Exception as exc:  # pragma: no cover - best effort diagnostic
        mc = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "y_soft": y_soft,
        "y_score": y_score,
        "y_ref": y_ref,
        "classification_at_0p5": cls,
        "threshold_calibration": cal,
        "soft_target": soft_m,
        "mc_dropout": mc,
        "score_min": float(y_score.min()) if y_score.size else 0.0,
        "score_max": float(y_score.max()) if y_score.size else 0.0,
        "score_median": float(np.median(y_score)) if y_score.size else 0.0,
    }


def dense_threshold_sweep(y_true: np.ndarray, y_score: np.ndarray, summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for t in np.round(np.arange(0.05, 0.9501, 0.01), 4):
        rows.append(_row_at_threshold(y_true, y_score, float(t), tag="grid"))
    special = []
    special.append(("t=0.50", 0.5))
    cal_best = summary.get("val_threshold_calibration_at_best_pr_auc", {})
    for key in ("threshold_max_val_f1", "threshold_max_min_precision_recall", "threshold_min_precision_0p5_max_recall"):
        v = cal_best.get(key)
        if v is not None:
            special.append((key, float(v)))
    for tag, t in special:
        rows.append(_row_at_threshold(y_true, y_score, t, tag=tag))
    rows.sort(key=lambda r: (r["threshold"], r["tag"]))
    return rows


def calibration_candidates(y_true: np.ndarray, y_score: np.ndarray) -> List[Dict[str, Any]]:
    grid = np.round(np.arange(0.01, 0.9901, 0.005), 4)
    rows = [_row_at_threshold(y_true, y_score, float(t)) for t in grid]

    def best(filter_fn, rank_fn, label: str) -> Optional[Dict[str, Any]]:
        cands = [r for r in rows if filter_fn(r)]
        if not cands:
            return None
        r = max(cands, key=rank_fn)
        out = dict(r)
        out["candidate_label"] = label
        out["offline_only"] = True
        return out

    out: List[Dict[str, Any]] = []

    r = best(lambda r: True, lambda r: (r["f1"], -abs(r["threshold"] - 0.5)), "max_f1")
    if r:
        out.append(r)
    r = best(lambda r: True, lambda r: (min(r["precision"], r["recall"]), -abs(r["threshold"] - 0.5)), "max_min_precision_recall")
    if r:
        out.append(r)
    r = best(lambda r: r["precision"] >= 0.70, lambda r: (r["recall"], -r["threshold"]), "precision_ge_0p70_max_recall")
    if r:
        out.append(r)
    r = best(lambda r: r["precision"] >= 0.80, lambda r: (r["recall"], -r["threshold"]), "precision_ge_0p80_max_recall")
    if r:
        out.append(r)
    r = best(lambda r: r["recall"] >= 0.80, lambda r: (r["precision"], r["threshold"]), "recall_ge_0p80_max_precision")
    if r:
        out.append(r)
    r = best(lambda r: r["recall"] >= 0.50, lambda r: (r["threshold"], r["precision"]), "conservative_v2_like_recall_ge_0p50_max_threshold")
    if r:
        out.append(r)
    return out


def score_distribution_row(score: np.ndarray) -> Dict[str, float]:
    if score.size == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "q10": 0.0, "q90": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": int(score.size),
        "mean": float(np.mean(score)),
        "std": float(np.std(score)),
        "median": float(np.median(score)),
        "q10": float(np.quantile(score, 0.1)),
        "q90": float(np.quantile(score, 0.9)),
        "min": float(np.min(score)),
        "max": float(np.max(score)),
    }


def reliability_bins(y_soft: np.ndarray, y_score: np.ndarray, y_ref: np.ndarray) -> List[Dict[str, Any]]:
    edges = np.round(np.arange(0.0, 1.0001, 0.1), 4)
    rows: List[Dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        if i == len(edges) - 2:
            mask = (y_score >= lo) & (y_score <= hi)
        else:
            mask = (y_score >= lo) & (y_score < hi)
        n = int(mask.sum())
        rows.append({
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "n": n,
            "mean_predicted_prob": float(y_score[mask].mean()) if n else 0.0,
            "mean_target_value": float(y_soft[mask].mean()) if n else 0.0,
            "derived_binary_positive_rate": float(y_ref[mask].mean()) if n else 0.0,
        })
    return rows


def try_matplotlib() -> Optional[Any]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F401
        return matplotlib
    except Exception:
        return None


def make_plots(
    out_dir: str,
    y_ref: np.ndarray,
    y_soft: np.ndarray,
    y_score: np.ndarray,
    sweep_rows: List[Dict[str, Any]],
    rel_rows: List[Dict[str, Any]],
    target_level_arr: Optional[np.ndarray],
) -> Dict[str, Any]:
    mpl = try_matplotlib()
    if mpl is None:
        return {"matplotlib_available": False, "plots": []}
    import matplotlib.pyplot as plt

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    made: List[str] = []

    try:
        from sklearn.metrics import precision_recall_curve, roc_curve
    except Exception:
        precision_recall_curve = None
        roc_curve = None

    if precision_recall_curve is not None:
        p, r, _ = precision_recall_curve(y_ref, y_score)
        fig = plt.figure(figsize=(5, 4))
        plt.plot(r, p)
        plt.xlabel("recall"); plt.ylabel("precision"); plt.title("v3 val PR curve (best_pr_auc)")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        f = os.path.join(plots_dir, "pr_curve.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    if roc_curve is not None:
        fpr, tpr, _ = roc_curve(y_ref, y_score)
        fig = plt.figure(figsize=(5, 4))
        plt.plot(fpr, tpr)
        plt.xlabel("fpr"); plt.ylabel("tpr"); plt.title("v3 val ROC curve (best_pr_auc)")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        f = os.path.join(plots_dir, "roc_curve.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    fig = plt.figure(figsize=(6, 4))
    bins = np.linspace(0, 1, 41)
    plt.hist(y_score[y_ref == 1], bins=bins, alpha=0.6, label="derived positive")
    plt.hist(y_score[y_ref == 0], bins=bins, alpha=0.6, label="derived negative")
    plt.xlabel("predicted_prob"); plt.ylabel("count"); plt.legend()
    plt.title("v3 val score by derived-binary")
    plt.tight_layout()
    f = os.path.join(plots_dir, "score_hist_by_derived_binary.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    if target_level_arr is not None:
        fig = plt.figure(figsize=(6, 4))
        for level in ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]:
            m = target_level_arr == level
            if m.any():
                plt.hist(y_score[m], bins=bins, alpha=0.5, label=f"{level} (n={int(m.sum())})")
        plt.xlabel("predicted_prob"); plt.ylabel("count"); plt.legend()
        plt.title("v3 val score by target_level")
        plt.tight_layout()
        f = os.path.join(plots_dir, "score_hist_by_target_level.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    grid_rows = [r for r in sweep_rows if r["tag"] == "grid"]
    if grid_rows:
        ts = [r["threshold"] for r in grid_rows]
        ps = [r["precision"] for r in grid_rows]
        rs = [r["recall"] for r in grid_rows]
        fs = [r["f1"] for r in grid_rows]
        fig = plt.figure(figsize=(6, 4))
        plt.plot(ts, ps, label="precision")
        plt.plot(ts, rs, label="recall")
        plt.plot(ts, fs, label="F1")
        plt.xlabel("threshold"); plt.ylabel("metric"); plt.legend()
        plt.title("v3 threshold sweep (offline-only)")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        f = os.path.join(plots_dir, "threshold_vs_prf1.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    if rel_rows:
        xs = [(r["bin_lo"] + r["bin_hi"]) / 2 for r in rel_rows]
        mp = [r["mean_predicted_prob"] for r in rel_rows]
        mt = [r["mean_target_value"] for r in rel_rows]
        dr = [r["derived_binary_positive_rate"] for r in rel_rows]
        fig = plt.figure(figsize=(6, 4))
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="ideal")
        plt.plot(mp, mt, "o-", label="mean target_value")
        plt.plot(mp, dr, "s-", label="derived positive rate")
        plt.xlabel("mean predicted_prob"); plt.ylabel("mean target / positive rate"); plt.legend()
        plt.title("v3 reliability/calibration plot")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        f = os.path.join(plots_dir, "calibration_reliability.png"); fig.savefig(f, dpi=110); plt.close(fig); made.append(f)

    return {"matplotlib_available": True, "plots": made}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Path to the v3 training run folder")
    ap.add_argument("--mc-samples", type=int, default=30)
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    assert os.path.isdir(run_dir), f"run_dir missing: {run_dir}"

    out_dir = os.path.join(run_dir, "offline_evaluation_calibration_prep")
    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    # Load summary.json for special thresholds + v2-like inputs
    summary_path = os.path.join(run_dir, "summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary_run = json.load(f)

    val_loader, val_rows, label_by_key, cfg, root, device = build_val_loader(run_dir)

    # Evaluate both checkpoints
    results: Dict[str, Dict[str, Any]] = {}
    for ckpt_name in ("checkpoint_best.pt", "checkpoint_best_pr_auc.pt"):
        model, ck_meta = load_model(run_dir, cfg, ckpt_name, device)
        ev = eval_checkpoint(model, val_loader, device, mc_samples=args.mc_samples)
        ev["meta"] = ck_meta
        results[ckpt_name] = ev

    # Choose primary checkpoint = best_pr_auc
    primary = results["checkpoint_best_pr_auc.pt"]
    y_soft = primary["y_soft"]
    y_score = primary["y_score"]
    y_ref = primary["y_ref"]

    # Reorder val_rows to match loader order (DataLoader with shuffle=False preserves order)
    # val_rows[i] corresponds to prediction i
    assert len(val_rows) == len(y_score), f"row/pred mismatch {len(val_rows)} vs {len(y_score)}"

    # Label join for metadata
    target_levels: List[str] = []
    target_values: List[float] = []
    sample_weights: List[float] = []
    class_groups: List[str] = []
    rule_ids: List[str] = []
    bag_ids: List[str] = []
    frame_ids: List[str] = []
    proposal_idxs: List[int] = []
    cls_names: List[str] = []
    for row in val_rows:
        key = (row["frame_id"], int(row["proposal_index"]))
        lab = label_by_key.get(key, {})
        prov = lab.get("provenance", {}) or {}
        target_levels.append(str(lab.get("target_level", "")))
        tv = lab.get("target_value")
        target_values.append(float(tv) if tv is not None else float("nan"))
        sw = lab.get("sample_weight")
        sample_weights.append(float(sw) if sw is not None else float("nan"))
        class_groups.append(str(prov.get("class_group", lab.get("class_group", ""))))
        rule_ids.append(str(prov.get("rule_id", lab.get("rule_id", lab.get("rule", "")))))
        bag_ids.append(str(lab.get("bag_id", row.get("bag_id", ""))))
        frame_ids.append(str(row.get("frame_id", lab.get("frame_id", ""))))
        proposal_idxs.append(int(row.get("proposal_index", -1)))
        cls_names.append(str(lab.get("proposal_class_name", row.get("class_name", ""))))

    target_level_arr = np.array(target_levels)
    class_group_arr = np.array(class_groups)

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    # 1. val_predictions.csv
    pred_rows: List[Dict[str, Any]] = []
    for i in range(len(val_rows)):
        pred_rows.append({
            "row_index": i,
            "bag_id": bag_ids[i],
            "frame_id": frame_ids[i],
            "proposal_index": proposal_idxs[i],
            "class_name": cls_names[i],
            "class_group": class_groups[i],
            "rule_id": rule_ids[i],
            "target_level": target_levels[i],
            "target_value": target_values[i],
            "derived_binary_target": int(y_ref[i]),
            "sample_weight": sample_weights[i],
            "predicted_prob": float(y_score[i]),
        })
    _write_csv(os.path.join(tables_dir, "val_predictions.csv"), pred_rows)

    # 2. checkpoint_comparison.csv
    ckpt_rows: List[Dict[str, Any]] = []
    for name, ev in results.items():
        cls = ev["classification_at_0p5"]
        cal = ev["threshold_calibration"]
        mc = ev["mc_dropout"] if isinstance(ev["mc_dropout"], dict) else {}
        row = {
            "checkpoint": name,
            "selection": ev["meta"].get("selection"),
            "epoch": ev["meta"].get("epoch"),
            "score_min": ev["score_min"],
            "score_max": ev["score_max"],
            "score_median": ev["score_median"],
            "val_pr_auc": cls.get("pr_auc"),
            "val_accuracy_at_0p5": cls.get("accuracy"),
            "val_precision_at_0p5": cls.get("precision_pos"),
            "val_recall_at_0p5": cls.get("recall_pos"),
            "val_f1_at_0p5": cls.get("f1_pos"),
            "n_val_pos": cls.get("n_val_pos"),
            "n_val_neg": cls.get("n_val_neg"),
            "soft_mse": ev["soft_target"].get("mse"),
            "soft_mae": ev["soft_target"].get("mae"),
            "threshold_max_val_f1": cal.get("threshold_max_val_f1"),
            "threshold_max_min_precision_recall": cal.get("threshold_max_min_precision_recall"),
            "threshold_min_precision_0p5_max_recall": cal.get("threshold_min_precision_0p5_max_recall"),
            "mc_mean_prob_mu": mc.get("mc_mean_prob_mu"),
            "mc_pred_var_mean": mc.get("mc_pred_var_mean"),
            "mc_pred_var_p90": mc.get("mc_pred_var_p90"),
            "degenerate_score_collapsed": bool(abs(ev["score_max"] - ev["score_min"]) < 1e-6),
        }
        ckpt_rows.append(row)
    _write_csv(os.path.join(tables_dir, "checkpoint_comparison.csv"), ckpt_rows)

    # 3. threshold_sweep.csv (primary = best_pr_auc)
    sweep_rows = dense_threshold_sweep(y_ref, y_score, summary_run)
    _write_csv(os.path.join(tables_dir, "threshold_sweep.csv"), sweep_rows)

    # 4. calibration_candidates.csv
    cand_rows = calibration_candidates(y_ref, y_score)
    _write_csv(os.path.join(tables_dir, "calibration_candidates.csv"), cand_rows)

    # 5. validation_score_distribution.csv (reliability bins + overall summary row)
    rel_rows = reliability_bins(y_soft, y_score, y_ref)
    overall_row = {
        "bin_lo": 0.0,
        "bin_hi": 1.0,
        "n": int(y_score.size),
        "mean_predicted_prob": float(y_score.mean()) if y_score.size else 0.0,
        "mean_target_value": float(y_soft.mean()) if y_soft.size else 0.0,
        "derived_binary_positive_rate": float(y_ref.mean()) if y_ref.size else 0.0,
        "tag": "overall",
    }
    _write_csv(os.path.join(tables_dir, "validation_score_distribution.csv"), rel_rows + [overall_row])

    # 6. target_level_score_summary.csv
    tl_rows: List[Dict[str, Any]] = []
    for level in ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]:
        m = target_level_arr == level
        d = score_distribution_row(y_score[m])
        d["target_level"] = level
        tl_rows.append(d)
    _write_csv(os.path.join(tables_dir, "target_level_score_summary.csv"), tl_rows)

    # 7. class_group_score_summary.csv (best-effort)
    cg_rows: List[Dict[str, Any]] = []
    groups = sorted({g for g in class_groups if g})
    n_joined = int((class_group_arr != "").sum())
    join_rate = float(n_joined / max(1, len(class_group_arr)))
    for g in groups:
        m = class_group_arr == g
        d = score_distribution_row(y_score[m])
        d["class_group"] = g
        d["derived_binary_positive_rate"] = float(y_ref[m].mean()) if m.any() else 0.0
        d["mean_target_value"] = float(y_soft[m].mean()) if m.any() else 0.0
        cg_rows.append(d)
    _write_csv(os.path.join(tables_dir, "class_group_score_summary.csv"), cg_rows)

    # 8. error_slice_summary.csv — target_level × predicted(>=0.5)
    err_rows: List[Dict[str, Any]] = []
    y_pred_05 = (y_score >= 0.5).astype(np.int32)
    for level in ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]:
        m = target_level_arr == level
        if not m.any():
            continue
        yref_m = y_ref[m]
        ypred_m = y_pred_05[m]
        cm = _confusion(yref_m, ypred_m)
        p, r, f1 = _prf(cm)
        err_rows.append({
            "target_level": level,
            "n": int(m.sum()),
            "derived_positive_rate": float(yref_m.mean()),
            "predicted_positive_rate_at_0p5": float(ypred_m.mean()),
            "tp": cm["tp"], "fp": cm["fp"], "tn": cm["tn"], "fn": cm["fn"],
            "precision_at_0p5": p, "recall_at_0p5": r, "f1_at_0p5": f1,
        })
    _write_csv(os.path.join(tables_dir, "error_slice_summary.csv"), err_rows)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    plot_info = make_plots(out_dir, y_ref, y_soft, y_score, sweep_rows, rel_rows, target_level_arr)

    # ------------------------------------------------------------------
    # v2 reference sanity
    # ------------------------------------------------------------------
    v2_ref_summary_path = os.path.join(
        root, "outputs", "phase5_reliability", "run_interactfeat_v20_20260416", "summary.json"
    )
    v2_info: Dict[str, Any] = {"path": v2_ref_summary_path}
    try:
        with open(v2_ref_summary_path, "r", encoding="utf-8") as f:
            v2 = json.load(f)
        v2_info["exists"] = True
        v2_info["best_val_pr_auc"] = v2.get("best_val_pr_auc")
        cls_best = v2.get("val_classification_at_best_pr_auc") or v2.get("val_classification_at_best") or {}
        v2_info["n_val_pos"] = cls_best.get("n_val_pos")
        v2_info["n_val_neg"] = cls_best.get("n_val_neg")
        v2_info["label_artifact"] = v2.get("label_artifact")
    except FileNotFoundError:
        v2_info["exists"] = False

    # ------------------------------------------------------------------
    # Readiness decision
    # ------------------------------------------------------------------
    primary_cls = primary["classification_at_0p5"]
    score_spread = primary["score_max"] - primary["score_min"]
    soft_mae = primary["soft_target"].get("mae", 1.0)
    pr_auc_primary = float(primary_cls.get("pr_auc", 0.0))

    # Reliability-bin monotonicity: predicted positive rate should be non-decreasing across bins with n>=5
    rel_with_n = [r for r in rel_rows if r["n"] >= 5]
    pos_rates = [r["derived_binary_positive_rate"] for r in rel_with_n]
    monotonic = all(pos_rates[i] <= pos_rates[i + 1] + 0.05 for i in range(len(pos_rates) - 1)) if len(pos_rates) >= 2 else False

    # target_level separation: mean(useful_clear) should exceed mean(not_useful)
    def _mean_of(level: str) -> Optional[float]:
        m = target_level_arr == level
        return float(y_score[m].mean()) if m.any() else None
    sep = {
        "useful_clear": _mean_of("useful_clear"),
        "useful_degraded": _mean_of("useful_degraded"),
        "ambiguous": _mean_of("ambiguous"),
        "not_useful": _mean_of("not_useful"),
    }

    checks = {
        "pr_auc_ge_0p55": pr_auc_primary >= 0.55,
        "score_spread_ge_0p5": score_spread >= 0.5,
        "soft_mae_le_0p50": soft_mae <= 0.50,
        "reliability_bins_roughly_monotonic": monotonic,
        "useful_clear_mean_gt_not_useful_mean": (
            sep["useful_clear"] is not None
            and sep["not_useful"] is not None
            and sep["useful_clear"] > sep["not_useful"]
        ),
        "best_bce_checkpoint_degenerate_as_expected": bool(
            ckpt_rows[0]["degenerate_score_collapsed"] if ckpt_rows and ckpt_rows[0]["checkpoint"] == "checkpoint_best.pt" else False
        ),
    }
    all_pass = all(v for k, v in checks.items() if k != "best_bce_checkpoint_degenerate_as_expected")
    if all_pass:
        readiness = "v3_checkpoint_ready_for_inactive_packaging"
    else:
        readiness = "v3_checkpoint_metrics_suspicious"

    # ------------------------------------------------------------------
    # summary.json (machine-readable)
    # ------------------------------------------------------------------
    summary: Dict[str, Any] = {
        "schema_version": "v3_offline_evaluation_calibration_prep_v1",
        "run_dir": run_dir,
        "out_dir": out_dir,
        "primary_checkpoint": "checkpoint_best_pr_auc.pt",
        "checkpoint_comparison": ckpt_rows,
        "primary_metrics_at_0p5": primary_cls,
        "primary_threshold_calibration": primary["threshold_calibration"],
        "primary_soft_target": primary["soft_target"],
        "primary_mc_dropout": primary["mc_dropout"],
        "primary_score_stats": {
            "min": primary["score_min"],
            "max": primary["score_max"],
            "median": primary["score_median"],
            "mean": float(y_score.mean()) if y_score.size else 0.0,
            "std": float(y_score.std()) if y_score.size else 0.0,
        },
        "val_split": {
            "n_val": int(y_score.size),
            "n_val_pos_derived_binary": int((y_ref == 1).sum()),
            "n_val_neg_derived_binary": int((y_ref == 0).sum()),
            "val_bags": sorted(cfg.get("val_bags", [])),
        },
        "target_level_score_summary": tl_rows,
        "class_group_join": {"n_joined": n_joined, "n_rows": int(len(val_rows)), "join_rate": join_rate},
        "class_group_score_summary": cg_rows,
        "error_slice_summary": err_rows,
        "reliability_bins": rel_rows,
        "calibration_candidates": cand_rows,
        "v2_reference_sanity": v2_info,
        "v2_vs_v3_caveat": (
            "v2 and v3 target definitions differ: v2 uses strict y_reliable (≈59 pos/1542 neg); "
            "v3 uses derived-binary target_value>=0.5 (782 pos/819 neg). PR-AUC is NOT directly comparable. "
            "The only safe claim is that v3 training is healthy relative to a degenerate baseline; "
            "bag-level offline evaluation is required before any promotion claim."
        ),
        "readiness_checks": checks,
        "readiness_label": readiness,
        "offline_only": True,
        "activation_invariants": {
            "active_operating_point_written": False,
            "paired_stack_modified": False,
            "active_checkpoint_changed": False,
            "runtime_threshold_changed": False,
            "bag_benchmark_run": False,
            "rosbag_replay_run": False,
            "image_perturbation_run": False,
        },
        "reminders": [
            "Candidate thresholds are OFFLINE-ONLY; they are NOT the runtime τ.",
            "Runtime τ remains packaged v2 ≈ 0.8823 until a v3 calibration task is explicitly approved.",
            "The user's premade real-world / image-level perturbation script is reserved for a LATER robustness step AFTER v3 inactive packaging and inactive bag benchmarking.",
        ],
        "plots": plot_info,
    }
    summary_out_path = os.path.join(out_dir, "v3_offline_evaluation_calibration_prep_summary.json")
    with open(summary_out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Wrote {summary_out_path}")
    print(f"Readiness: {readiness}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
