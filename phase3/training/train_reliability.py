#!/usr/bin/env python3
"""Phase 5 PRIMARY: proxy reliability classification + MC-dropout uncertainty."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support
except ImportError:  # pragma: no cover
    accuracy_score = None  # type: ignore
    average_precision_score = None  # type: ignore
    precision_recall_fscore_support = None  # type: ignore

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.common import load_config, resolve_path, set_seed
from training.config_utils import merge_paired_stack_paths
from training.dataset import load_manifest_rows, split_rows_by_bag
from training.dataset_reliability import (
    DERIVED_BINARY_THRESHOLD,
    PairedReliabilityDataset,
    filter_rows_with_labels,
    load_reliability_labels,
    summarize_label_modes,
)
from training.features import handcrafted_fusion_input_dim
from training.mc_dropout import mc_dropout_probs
from training.model import ReliabilityFusionMLP


def weighted_bce_logits(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted BCE with soft-target support.

    ``binary_cross_entropy_with_logits`` accepts ``y ∈ [0, 1]`` natively, so
    this is unchanged for v2 binary labels and correct for v3 graded
    soft targets (``target_value`` ∈ {0.0, 0.4, 0.7, 1.0}).
    """
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * w).sum() / w.sum().clamp_min(1e-6)


def derived_binary_np(y_soft: np.ndarray, threshold: float = DERIVED_BINARY_THRESHOLD) -> np.ndarray:
    """Project soft targets to a binary reference for metrics only.

    For v2 labels (already ∈ {0.0, 1.0}) this is the identity, so all
    v2 metric values remain byte-stable. For v3 soft labels
    ({0.0, 0.4, 0.7, 1.0}) this applies the documented
    ``useful_clear ∪ useful_degraded → 1`` projection from
    ``configs/label_spec_reliability_v3.yaml`` + the v3 distribution review.
    The training loss itself keeps using the soft target.
    """
    return (np.asarray(y_soft, dtype=np.float64) >= threshold).astype(np.int32)


def soft_target_metrics(y_soft: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Regression-style diagnostics between sigmoid(logit) and the soft target.

    Reported in both v2 and v3 training: on v2 these collapse to standard
    BCE-surface stats, on v3 they are the primary loss-quality signal.
    """
    y_soft = np.asarray(y_soft, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_soft.size == 0:
        return {"mse": 0.0, "mae": 0.0, "n": 0}
    d = y_prob - y_soft
    return {
        "mse": float(np.mean(d * d)),
        "mae": float(np.mean(np.abs(d))),
        "n": int(y_soft.size),
    }


@torch.no_grad()
def evaluate_deterministic(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    out = evaluate_val_detailed(model, loader, device)
    return {"bce": out["bce"], "acc": out["acc"]}


@torch.no_grad()
def evaluate_val_detailed(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Dict[str, Any]:
    """Single val pass.

    Reports, in order:
      * ``bce`` — weighted BCE on the (possibly soft) target.
      * ``acc`` — accuracy of the 0.5 prediction against the derived-binary
        reference. On v2 this is identical to the historical acc. On v3
        it evaluates against the documented ``target_value >= 0.5``
        projection.
      * ``classification`` — sklearn metrics (PR-AUC, F1 @ 0.5, …)
        computed on the derived-binary reference, which is v2-identity
        for v2 labels.
      * ``soft_target`` — soft-target MSE/MAE between sigmoid(logit) and
        the (possibly soft) target. On v2 this is still meaningful
        (binary target, continuous prob).
    """
    model.eval()
    losses: List[float] = []
    ys_soft: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    for xb, yb, wb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        wb = wb.to(device)
        logits = model(xb)
        losses.append(weighted_bce_logits(logits, yb, wb).item())
        p = torch.sigmoid(logits).cpu().numpy()
        ys_soft.append(yb.cpu().numpy())
        probs.append(p)
    y_soft = np.concatenate(ys_soft) if ys_soft else np.zeros(0, dtype=np.float64)
    y_score = np.concatenate(probs) if probs else np.zeros(0, dtype=np.float64)
    y_ref = derived_binary_np(y_soft)
    pred_bin = (y_score >= 0.5).astype(np.int32)
    if y_ref.size:
        acc = float(np.mean(pred_bin == y_ref))
    else:
        acc = 0.0
    cls = classification_metrics(y_ref, y_score)
    soft_m = soft_target_metrics(y_soft, y_score)
    return {
        "bce": float(np.mean(losses)) if losses else 0.0,
        "acc": acc,
        "classification": cls,
        "soft_target": soft_m,
    }


@torch.no_grad()
def evaluate_mc_dropout(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_samples: int,
) -> Dict[str, float]:
    """Predictive mean/variance of probabilities under MC dropout."""
    all_means, all_vars = [], []
    for xb, yb, _wb in loader:
        xb = xb.to(device)
        mean_p, var_p = mc_dropout_probs(model, xb, n_samples, device=device)
        all_means.append(mean_p.cpu())
        all_vars.append(var_p.cpu())
    means = torch.cat(all_means)
    vars_ = torch.cat(all_vars)
    return {
        "mc_mean_prob_mu": float(means.mean().item()),
        "mc_pred_var_mean": float(vars_.mean().item()),
        "mc_pred_var_p90": float(np.quantile(vars_.numpy(), 0.9)),
    }


@torch.no_grad()
def collect_val_predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y_soft, y_score).

    ``y_soft`` is the raw target (v2: ∈ {0, 1}; v3: ∈ [0, 1]). Callers that
    want a binary reference for metrics should pass it through
    :func:`derived_binary_np`.
    """
    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    for xb, yb, _wb in loader:
        xb = xb.to(device)
        logits = model(xb)
        p = torch.sigmoid(logits).cpu().numpy()
        ys.append(yb.cpu().numpy())
        probs.append(p)
    return np.concatenate(ys), np.concatenate(probs)


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(np.int32)
    if accuracy_score is None:
        return {"accuracy": float(np.mean(y_pred == y_true))}
    pr, rc, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    pr_auc = float(average_precision_score(y_true, y_score))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_pos": float(pr),
        "recall_pos": float(rc),
        "f1_pos": float(f1),
        "pr_auc": pr_auc,
        "n_val_pos": int((y_true == 1).sum()),
        "n_val_neg": int((y_true == 0).sum()),
        "decision_threshold": float(threshold),
    }


def _threshold_candidates(y_score: np.ndarray) -> np.ndarray:
    """Deterministic candidate thresholds: unique scores, midpoints, and a coarse grid."""
    y_score = np.asarray(y_score, dtype=np.float64)
    uniq = np.unique(np.concatenate([y_score, [0.0, 1.0]]))
    mids = (uniq[1:] + uniq[:-1]) / 2.0
    grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    c = np.unique(np.concatenate([uniq, mids, grid]))
    return np.clip(c, 0.0, 1.0)


def threshold_calibration_report(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    """
    Sweep validation scores for operating thresholds. PR-AUC is threshold-free and repeated
    in each metrics dict for convenience; primary outputs are optimal thresholds and metrics.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    out: Dict[str, Any] = {
        "criterion_notes": {
            "max_val_f1": "threshold maximizing binary F1 on validation",
            "max_min_precision_recall": "threshold maximizing min(precision_pos, recall_pos) (balanced P/R)",
            "min_precision_0.5_max_recall": "among thresholds with precision_pos >= 0.5, maximize recall; null if infeasible",
        },
    }
    if accuracy_score is None or len(y_true) == 0:
        return out

    candidates = _threshold_candidates(y_score)
    best_f1_t: Optional[float] = None
    best_f1_m: Optional[Dict[str, float]] = None
    best_f1 = -1.0
    best_bal_t: Optional[float] = None
    best_bal_m: Optional[Dict[str, float]] = None
    best_bal = -1.0

    for t in candidates:
        tf = float(t)
        m = classification_metrics(y_true, y_score, threshold=tf)
        f1v = m["f1_pos"]
        p, r = m["precision_pos"], m["recall_pos"]
        bal = min(p, r) if (p + r) > 0 else 0.0
        if f1v > best_f1 or (f1v == best_f1 and (best_f1_t is None or tf < best_f1_t)):
            best_f1 = f1v
            best_f1_t = tf
            best_f1_m = m
        if bal > best_bal or (bal == best_bal and (best_bal_t is None or tf < best_bal_t)):
            best_bal = bal
            best_bal_t = tf
            best_bal_m = m

    out["n_thresholds_evaluated"] = int(len(candidates))
    out["score_min"] = float(y_score.min()) if y_score.size else None
    out["score_max"] = float(y_score.max()) if y_score.size else None
    out["score_median"] = float(np.median(y_score)) if y_score.size else None

    if best_f1_t is not None and best_f1_m is not None:
        out["threshold_max_val_f1"] = best_f1_t
        out["metrics_at_threshold_max_val_f1"] = best_f1_m
    if best_bal_t is not None and best_bal_m is not None:
        out["threshold_max_min_precision_recall"] = best_bal_t
        out["metrics_at_threshold_max_min_precision_recall"] = best_bal_m

    p_floor = 0.5
    best_r = -1.0
    best_t_mp: Optional[float] = None
    best_m_mp: Optional[Dict[str, float]] = None
    for t in candidates:
        m = classification_metrics(y_true, y_score, threshold=float(t))
        if m["precision_pos"] >= p_floor:
            if m["recall_pos"] > best_r or (
                m["recall_pos"] == best_r and best_t_mp is not None and float(t) < best_t_mp
            ):
                best_r = m["recall_pos"]
                best_t_mp = float(t)
                best_m_mp = m
    if best_t_mp is not None and best_m_mp is not None:
        out["threshold_min_precision_0p5_max_recall"] = best_t_mp
        out["metrics_at_min_precision_0p5_max_recall"] = best_m_mp
    else:
        out["threshold_min_precision_0p5_max_recall"] = None
        out["metrics_at_min_precision_0p5_max_recall"] = None

    return out


def _print_threshold_calibration_banner(label: str, cal: Dict[str, Any]) -> None:
    if not cal or "threshold_max_val_f1" not in cal:
        return
    t1 = cal.get("threshold_max_val_f1")
    m1 = cal.get("metrics_at_threshold_max_val_f1") or {}
    t2 = cal.get("threshold_max_min_precision_recall")
    m2 = cal.get("metrics_at_threshold_max_min_precision_recall") or {}
    print(f"  Calibrated val ({label})  max-F1 @ t={t1:.4f}  P {m1.get('precision_pos', 0):.3f}  "
          f"R {m1.get('recall_pos', 0):.3f}  F1 {m1.get('f1_pos', 0):.3f}  PR-AUC {m1.get('pr_auc', 0):.3f}")
    if t2 is not None:
        print(f"  Calibrated val ({label})  max-min(P,R) @ t={t2:.4f}  P {m2.get('precision_pos', 0):.3f}  "
              f"R {m2.get('recall_pos', 0):.3f}  F1 {m2.get('f1_pos', 0):.3f}  PR-AUC {m2.get('pr_auc', 0):.3f}")
    tmp = cal.get("threshold_min_precision_0p5_max_recall")
    mm = cal.get("metrics_at_min_precision_0p5_max_recall")
    if tmp is not None and mm:
        print(f"  Calibrated val ({label})  P>=0.5 max-R @ t={tmp:.4f}  P {mm.get('precision_pos', 0):.3f}  "
              f"R {mm.get('recall_pos', 0):.3f}  F1 {mm.get('f1_pos', 0):.3f}")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """One training epoch.

    The loss itself uses the (possibly soft) target value. The reported
    ``acc`` is computed against the derived-binary reference
    (``target_value >= 0.5``) so that it is comparable across v2 and v3
    runs. On v2, this is byte-identical to the historical ``acc`` because
    v2 targets are already ∈ {0, 1}.
    """
    model.train()
    losses, correct, total = [], 0.0, 0
    for xb, yb, wb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        wb = wb.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = weighted_bce_logits(logits, yb, wb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        pred = (torch.sigmoid(logits.detach()) >= 0.5).float()
        yb_ref = (yb >= DERIVED_BINARY_THRESHOLD).float()
        correct += (pred == yb_ref).sum().item()
        total += yb.numel()
    return {"bce": float(np.mean(losses)), "acc": float(correct / max(1, total))}


def run_calibrate_checkpoint(checkpoint_path: str, config_path: str, *, merge_summary: bool = True) -> int:
    """Load a saved reliability checkpoint and write validation threshold calibration (no training)."""
    cfg = load_config(config_path if os.path.isabs(config_path) else os.path.join(_ROOT, config_path))
    cfg.setdefault("project_root", _ROOT)
    cfg = merge_paired_stack_paths(cfg)
    root = cfg["project_root"]
    set_seed(int(cfg.get("seed", 42)))

    manifest = resolve_path(root, cfg["proposal_paired_manifest"])
    label_path = resolve_path(root, cfg["label_artifact"])
    if not os.path.isfile(label_path):
        print(f"Missing label file {label_path}", file=sys.stderr)
        return 1
    label_by_key = load_reliability_labels(label_path)
    all_rows = load_manifest_rows(manifest)
    val_bags = set(cfg.get("val_bags", []))
    _train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    val_rows = filter_rows_with_labels(val_rows, label_by_key)
    if not val_rows:
        print("val_rows empty after label join", file=sys.stderr)
        return 1

    bs = int(cfg.get("batch_size", 32))
    val_ds = PairedReliabilityDataset(root, val_rows, label_by_key)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    device = torch.device(cfg.get("device", "cpu"))
    in_dim = handcrafted_fusion_input_dim()
    model = ReliabilityFusionMLP(
        in_features=in_dim,
        hidden=int(cfg.get("hidden", 64)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)
    ckpt_path = checkpoint_path if os.path.isabs(checkpoint_path) else os.path.join(root, checkpoint_path)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model_state"])
    y_soft, y_s = collect_val_predictions(model, val_loader, device)
    y_ref = derived_binary_np(y_soft)
    val_c = classification_metrics(y_ref, y_s, threshold=0.5)
    cal = threshold_calibration_report(y_ref, y_s)
    run_dir = os.path.dirname(os.path.abspath(ckpt_path))
    report = {
        "checkpoint": ckpt_path,
        "selection": ck.get("selection"),
        "epoch": ck.get("epoch"),
        "val_classification_threshold_0p5": val_c,
        "val_threshold_calibration": cal,
    }
    standalone_path = os.path.join(run_dir, "threshold_calibration_standalone.json")
    with open(standalone_path, "w", encoding="utf-8") as sf:
        json.dump(report, sf, indent=2)
    print(f"Wrote {standalone_path}")
    vb = val_c
    print(
        f"Val @ t=0.5: acc {vb['accuracy']:.3f}  P {vb.get('precision_pos', 0):.3f}  "
        f"R {vb.get('recall_pos', 0):.3f}  F1 {vb.get('f1_pos', 0):.3f}  PR-AUC {vb.get('pr_auc', 0):.3f}"
    )
    _print_threshold_calibration_banner("calibrate-only", cal)
    if merge_summary:
        summary_path = os.path.join(run_dir, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path, "r", encoding="utf-8") as sf:
                s = json.load(sf)
            sel = ck.get("selection")
            if sel == "max_val_pr_auc":
                s["val_threshold_calibration_at_best_pr_auc"] = cal
            elif sel == "min_val_bce":
                s["val_threshold_calibration_at_best"] = cal
            with open(summary_path, "w", encoding="utf-8") as sf:
                json.dump(s, sf, indent=2)
            print(f"Merged threshold calibration into {summary_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "phase5_reliability_train.yaml"))
    ap.add_argument("--run-id", default=None, dest="run_id", help="Override run subdirectory under output_dir")
    ap.add_argument(
        "--calibrate-checkpoint",
        default=None,
        metavar="PATH",
        help="Load checkpoint and write validation threshold calibration only (no training)",
    )
    ap.add_argument(
        "--no-merge-summary",
        action="store_true",
        help="With --calibrate-checkpoint, do not patch summary.json in the run directory",
    )
    args = ap.parse_args()
    if args.calibrate_checkpoint:
        return run_calibrate_checkpoint(
            args.calibrate_checkpoint,
            args.config,
            merge_summary=not args.no_merge_summary,
        )

    cfg = load_config(args.config if os.path.isabs(args.config) else os.path.join(_ROOT, args.config))
    cfg.setdefault("project_root", _ROOT)
    cfg = merge_paired_stack_paths(cfg)
    if args.run_id:
        cfg["run_id"] = args.run_id

    root = cfg["project_root"]
    set_seed(int(cfg.get("seed", 42)))

    manifest = resolve_path(root, cfg["proposal_paired_manifest"])
    label_path = resolve_path(root, cfg["label_artifact"])
    if not os.path.isfile(label_path):
        print(
            f"Missing label file {label_path}. Run:\n"
            f"  PYTHONPATH=. python3 training/labels/generate_reliability_labels.py --config {args.config}\n",
            file=sys.stderr,
        )
        return 1

    label_by_key = load_reliability_labels(label_path)
    all_rows = load_manifest_rows(manifest)
    val_bags = set(cfg.get("val_bags", []))
    train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    train_rows = filter_rows_with_labels(train_rows, label_by_key)
    val_rows = filter_rows_with_labels(val_rows, label_by_key)
    if not train_rows or not val_rows:
        print("train_rows or val_rows empty after label join", file=sys.stderr)
        return 1

    run_id = cfg.get("run_id") or time.strftime("run_%Y%m%d_%H%M%S")
    out_root = resolve_path(root, cfg.get("output_dir", "outputs/phase5_reliability"))
    run_dir = os.path.join(out_root, run_id)
    os.makedirs(run_dir, exist_ok=True)

    bs = int(cfg.get("batch_size", 32))
    train_ds = PairedReliabilityDataset(root, train_rows, label_by_key)
    val_ds = PairedReliabilityDataset(root, val_rows, label_by_key)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    device = torch.device(cfg.get("device", "cpu"))
    in_dim = handcrafted_fusion_input_dim()
    model = ReliabilityFusionMLP(
        in_features=in_dim,
        hidden=int(cfg.get("hidden", 64)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))

    mc_samples = int(cfg.get("mc_samples", 30))
    mc_every = int(cfg.get("mc_eval_every_epochs", 10))

    best_val = float("inf")
    best_path = os.path.join(run_dir, "checkpoint_best.pt")
    best_pr_auc = -1.0
    best_pr_auc_epoch: Optional[int] = None
    best_pr_auc_path = os.path.join(run_dir, "checkpoint_best_pr_auc.pt")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    mc_summaries = os.path.join(run_dir, "mc_dropout_val.jsonl")
    epochs = int(cfg.get("epochs", 60))

    with open(metrics_path, "w", encoding="utf-8") as mf, open(mc_summaries, "w", encoding="utf-8") as mcf:
        for epoch in range(1, epochs + 1):
            tr = train_one_epoch(model, train_loader, opt, device)
            va_detail = evaluate_val_detailed(model, val_loader, device)
            va = {"bce": va_detail["bce"], "acc": va_detail["acc"]}
            cls_ep = va_detail["classification"]
            rec = {
                "epoch": epoch,
                "task": "reliability",
                "train": tr,
                "val_deterministic": va,
                "val_classification": {
                    "pr_auc": cls_ep.get("pr_auc"),
                    "f1_pos": cls_ep.get("f1_pos"),
                    "precision_pos": cls_ep.get("precision_pos"),
                    "recall_pos": cls_ep.get("recall_pos"),
                },
                "val_soft_target": va_detail.get("soft_target"),
            }
            if mc_every > 0 and (epoch % mc_every == 0 or epoch == epochs):
                mc_stats = evaluate_mc_dropout(model, val_loader, device, mc_samples)
                rec["val_mc_dropout"] = mc_stats
                mcf.write(json.dumps({"epoch": epoch, **mc_stats}) + "\n")
                mcf.flush()
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            mc_msg = ""
            if "val_mc_dropout" in rec:
                mc = rec["val_mc_dropout"]
                mc_msg = f"  mc_var_mean {mc['mc_pred_var_mean']:.6f}"
            pr_auc_ep = float(cls_ep.get("pr_auc", 0.0))
            if pr_auc_ep != pr_auc_ep:  # NaN PR-AUC (degenerate val predictions)
                pr_auc_ep = -1.0
            print(
                f"[reliability] epoch {epoch:03d}  train bce {tr['bce']:.4f} acc {tr['acc']:.3f}  |  "
                f"val bce {va['bce']:.4f} acc {va['acc']:.3f}  pr_auc {pr_auc_ep:.3f}{mc_msg}"
            )
            if va["bce"] < best_val:
                best_val = va["bce"]
                torch.save(
                    {
                        "epoch": epoch,
                        "task": "reliability",
                        "selection": "min_val_bce",
                        "model_state": model.state_dict(),
                        "val_bce": va["bce"],
                        "val_acc": va["acc"],
                        "val_pr_auc": pr_auc_ep,
                        "config": cfg,
                        "label_artifact": cfg["label_artifact"],
                    },
                    best_path,
                )
            if pr_auc_ep > best_pr_auc:
                best_pr_auc = pr_auc_ep
                best_pr_auc_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "task": "reliability",
                        "selection": "max_val_pr_auc",
                        "model_state": model.state_dict(),
                        "val_bce": va["bce"],
                        "val_acc": va["acc"],
                        "val_pr_auc": pr_auc_ep,
                        "config": cfg,
                        "label_artifact": cfg["label_artifact"],
                    },
                    best_pr_auc_path,
                )

    def _finalize_checkpoint(ckpt_path: str, label: str) -> Dict[str, Any]:
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model_state"])
        y_soft, y_s = collect_val_predictions(model, val_loader, device)
        y_ref = derived_binary_np(y_soft)
        val_c = classification_metrics(y_ref, y_s, threshold=0.5)
        cal = threshold_calibration_report(y_ref, y_s)
        soft_m = soft_target_metrics(y_soft, y_s)
        mc = evaluate_mc_dropout(model, val_loader, device, mc_samples)
        return {
            "checkpoint": ckpt_path,
            "epoch": ck.get("epoch"),
            "val_bce_at_checkpoint": ck.get("val_bce"),
            "val_pr_auc_at_checkpoint": ck.get("val_pr_auc"),
            "val_classification": val_c,
            "val_threshold_calibration": cal,
            "val_soft_target": soft_m,
            "mc_dropout": {"n_samples": mc_samples, "at_checkpoint_val": mc},
        }

    ckpt_bce = _finalize_checkpoint(best_path, "bce")
    if best_pr_auc_epoch is None or not os.path.isfile(best_pr_auc_path):
        ckpt_pr: Optional[Dict[str, Any]] = None
    else:
        ckpt_pr = _finalize_checkpoint(best_pr_auc_path, "pr_auc")

    label_mode_info = summarize_label_modes(label_by_key)
    summary = {
        "task": "reliability_primary",
        "run_id": run_id,
        "best_val_bce": best_val,
        "best_checkpoint_epoch": ckpt_bce["epoch"],
        "checkpoint": best_path,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "val_bags": sorted(val_bags),
        "branch_stack": cfg.get("branch_stack"),
        "label_artifact": cfg["label_artifact"],
        "label_spec_path": cfg.get("label_spec_path"),
        "label_mode": label_mode_info["label_mode"],
        "target_source": label_mode_info["target_source"],
        "metric_target_source": label_mode_info["metric_target_source"],
        "derived_binary_threshold": DERIVED_BINARY_THRESHOLD,
        "label_mode_details": label_mode_info,
        "val_classification_at_best": ckpt_bce["val_classification"],
        "val_threshold_calibration_at_best": ckpt_bce["val_threshold_calibration"],
        "val_soft_target_at_best": ckpt_bce["val_soft_target"],
        "mc_dropout": {
            "n_samples": mc_samples,
            "at_best_checkpoint_val": ckpt_bce["mc_dropout"]["at_checkpoint_val"],
        },
        "checkpoint_best_pr_auc": best_pr_auc_path if ckpt_pr else None,
        "best_val_pr_auc": best_pr_auc if ckpt_pr else None,
        "best_pr_auc_checkpoint_epoch": best_pr_auc_epoch,
        "val_classification_at_best_pr_auc": ckpt_pr["val_classification"] if ckpt_pr else None,
        "val_threshold_calibration_at_best_pr_auc": ckpt_pr["val_threshold_calibration"] if ckpt_pr else None,
        "val_soft_target_at_best_pr_auc": ckpt_pr["val_soft_target"] if ckpt_pr else None,
        "mc_dropout_at_best_pr_auc": ckpt_pr["mc_dropout"] if ckpt_pr else None,
        "checkpoint_comparison": {
            "min_val_bce": {
                "epoch": ckpt_bce["epoch"],
                "val_bce": ckpt_bce["val_bce_at_checkpoint"],
                "val_pr_auc_at_epoch_select": ckpt_bce["val_pr_auc_at_checkpoint"],
                "metrics_at_selection_metric": ckpt_bce["val_classification"],
                "threshold_calibration": ckpt_bce["val_threshold_calibration"],
            },
            "max_val_pr_auc": ckpt_pr
            and {
                "epoch": ckpt_pr["epoch"],
                "val_bce_at_checkpoint": ckpt_pr["val_bce_at_checkpoint"],
                "val_pr_auc_at_epoch_select": ckpt_pr["val_pr_auc_at_checkpoint"],
                "metrics_at_selection_metric": ckpt_pr["val_classification"],
                "threshold_calibration": ckpt_pr["val_threshold_calibration"],
            },
        },
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    vb = ckpt_bce["val_classification"]
    print(f"Wrote {best_path}  best val BCE {best_val:.4f}")
    print(
        f"Val @ best-BCE ckpt: acc {vb['accuracy']:.3f}  "
        f"P {vb.get('precision_pos', 0):.3f}  R {vb.get('recall_pos', 0):.3f}  "
        f"F1 {vb.get('f1_pos', 0):.3f}  PR-AUC {vb.get('pr_auc', 0):.3f}"
    )
    mcb = ckpt_bce["mc_dropout"]["at_checkpoint_val"]
    print(
        f"MC @ best-BCE: var_mean {mcb['mc_pred_var_mean']:.6f}  "
        f"var_p90 {mcb['mc_pred_var_p90']:.6f}  mean_prob_mu {mcb['mc_mean_prob_mu']:.6f}"
    )
    _print_threshold_calibration_banner("best-BCE ckpt", ckpt_bce["val_threshold_calibration"])
    if ckpt_pr:
        vp = ckpt_pr["val_classification"]
        print(f"Wrote {best_pr_auc_path}  best val PR-AUC {best_pr_auc:.4f} (epoch {best_pr_auc_epoch})")
        print(
            f"Val @ best-PR-AUC ckpt: acc {vp['accuracy']:.3f}  "
            f"P {vp.get('precision_pos', 0):.3f}  R {vp.get('recall_pos', 0):.3f}  "
            f"F1 {vp.get('f1_pos', 0):.3f}  PR-AUC {vp.get('pr_auc', 0):.3f}"
        )
        mcp = ckpt_pr["mc_dropout"]["at_checkpoint_val"]
        print(
            f"MC @ best-PR-AUC: var_mean {mcp['mc_pred_var_mean']:.6f}  "
            f"var_p90 {mcp['mc_pred_var_p90']:.6f}  mean_prob_mu {mcp['mc_mean_prob_mu']:.6f}"
        )
        _print_threshold_calibration_banner("best-PR-AUC ckpt", ckpt_pr["val_threshold_calibration"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
