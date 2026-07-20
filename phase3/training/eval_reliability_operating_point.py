#!/usr/bin/env python3
"""Evaluate packaged reliability model: load operating_point.json + checkpoint, report metrics at t=0.5 vs active threshold."""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from training.reliability_operating_point import (
    active_decision_threshold,
    build_val_loader_for_operating_point,
    collect_probabilities,
    load_operating_point,
    load_reliability_model_from_checkpoint,
    resolve_project_root_for_operating_point,
    resolve_under_root,
)
from training.train_reliability import classification_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate reliability at packaged operating point.")
    ap.add_argument(
        "--operating-point",
        default=os.path.join(_ROOT, "configs", "active_reliability_operating_point.json"),
        help="Path to operating_point.json (default: configs/active_reliability_operating_point.json)",
    )
    ap.add_argument("--project-root", default=None, help="Override project root (default: from JSON or configs/ parent)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    op_path = args.operating_point if os.path.isabs(args.operating_point) else os.path.join(_ROOT, args.operating_point)
    data = load_operating_point(op_path)
    root = resolve_project_root_for_operating_point(op_path, data, args.project_root)
    ck_rel = data["checkpoint_path_relative"]
    ck_path = resolve_under_root(root, ck_rel)
    if not os.path.isfile(ck_path):
        print(f"Missing checkpoint: {ck_path}", file=sys.stderr)
        return 1

    device = torch.device(args.device)
    model, _ck = load_reliability_model_from_checkpoint(ck_path, device)
    val_loader, _cfg, _rows = build_val_loader_for_operating_point(data, root)

    y_true, y_score = collect_probabilities(model, val_loader, device)
    t_active = active_decision_threshold(data)
    m05 = classification_metrics(y_true, y_score, threshold=0.5)
    m_act = classification_metrics(y_true, y_score, threshold=t_active)

    ref = data.get("active_operating_policy", {}).get("metrics_at_active_threshold", {})
    pr_auc_stored = data.get("validation", {}).get("pr_auc")

    print(json.dumps({"operating_point": op_path, "checkpoint": ck_path, "n_val": int(len(y_true))}, indent=2))
    print("--- metrics @ t=0.5 (reference only, not default) ---")
    print(json.dumps(m05, indent=2))
    print(f"--- metrics @ active threshold ({data['active_operating_policy']['default_threshold_criterion']} t={t_active}) ---")
    print(json.dumps(m_act, indent=2))
    if ref:
        d_f1 = abs(m_act.get("f1_pos", 0) - ref.get("f1_pos", 0))
        d_pr = abs(m_act.get("precision_pos", 0) - ref.get("precision_pos", 0))
        d_rc = abs(m_act.get("recall_pos", 0) - ref.get("recall_pos", 0))
        print(f"--- drift vs packaged metrics (abs delta F1/P/R): {d_f1:.6f} {d_pr:.6f} {d_rc:.6f} ---")
        if d_f1 > 0.02 or d_pr > 0.02 or d_rc > 0.02:
            print("WARNING: metrics differ from packaged snapshot (retrain or env change?).", file=sys.stderr)
    if pr_auc_stored is not None:
        d_auc = abs(m_act.get("pr_auc", 0) - pr_auc_stored)
        print(f"PR-AUC recompute vs packaged: {m_act.get('pr_auc')} (packaged {pr_auc_stored}, |Δ|={d_auc:.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
