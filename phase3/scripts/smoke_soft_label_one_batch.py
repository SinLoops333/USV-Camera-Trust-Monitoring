#!/usr/bin/env python3
"""One-batch dataset+model smoke for v2 and v3 labels.

This goes one step beyond ``validate_trainer_soft_label_support.py``: it
instantiates a real ``PairedReliabilityDataset`` on the real v2 and v3
configs, pulls one training batch through a fresh ``ReliabilityFusionMLP``,
computes weighted BCE and the evaluator, and dumps numbers. It does
**not** train, save a checkpoint, or touch any active artifact.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.common import load_config, resolve_path, set_seed  # noqa: E402
from training.config_utils import merge_paired_stack_paths  # noqa: E402
from training.dataset import load_manifest_rows, split_rows_by_bag  # noqa: E402
from training.dataset_reliability import (  # noqa: E402
    PairedReliabilityDataset,
    filter_rows_with_labels,
    load_reliability_labels,
    summarize_label_modes,
)
from training.features import handcrafted_fusion_input_dim  # noqa: E402
from training.model import ReliabilityFusionMLP  # noqa: E402
from training.train_reliability import (  # noqa: E402
    derived_binary_np,
    evaluate_val_detailed,
    soft_target_metrics,
    weighted_bce_logits,
)


def _run_one(config_rel: str) -> Dict[str, Any]:
    cfg_path = os.path.join(_ROOT, config_rel)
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
    train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    train_rows = filter_rows_with_labels(train_rows, label_by_key)
    val_rows = filter_rows_with_labels(val_rows, label_by_key)

    ds = PairedReliabilityDataset(root, train_rows[:32], label_by_key)
    loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=False, num_workers=0)
    device = torch.device("cpu")
    model = ReliabilityFusionMLP(
        in_features=handcrafted_fusion_input_dim(),
        hidden=int(cfg.get("hidden", 64)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)
    model.eval()

    xb, yb, wb = next(iter(loader))
    with torch.no_grad():
        logits = model(xb)
    loss = weighted_bce_logits(logits, yb, wb).item()

    y_soft_np = yb.cpu().numpy()
    y_score_np = torch.sigmoid(logits).cpu().numpy()
    y_ref_np = derived_binary_np(y_soft_np)
    soft_m = soft_target_metrics(y_soft_np, y_score_np)

    val_ds = PairedReliabilityDataset(root, val_rows[:64], label_by_key)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    va = evaluate_val_detailed(model, val_loader, device)

    modes = summarize_label_modes(label_by_key)
    return {
        "config": config_rel,
        "label_mode": modes["label_mode"],
        "target_source": modes["target_source"],
        "metric_target_source": modes["metric_target_source"],
        "one_batch_size": int(yb.shape[0]),
        "one_batch_loss": float(loss),
        "one_batch_soft_target_distinct": sorted({float(v) for v in y_soft_np.tolist()}),
        "one_batch_y_ref_distinct": sorted({int(v) for v in y_ref_np.tolist()}),
        "one_batch_soft_target_metrics": soft_m,
        "val_detailed": {
            "bce": va["bce"],
            "acc": va["acc"],
            "classification": {k: va["classification"].get(k) for k in ("pr_auc", "f1_pos", "precision_pos", "recall_pos")},
            "soft_target": va["soft_target"],
        },
    }


def main() -> int:
    out = {
        "v2": _run_one("configs/phase5_reliability_train.yaml"),
        "v3": _run_one("configs/phase5_reliability_train_v3_enriched_v1.yaml"),
    }
    print(json.dumps(out, indent=2))
    out_dir = os.path.join(_ROOT, "outputs/phase5_reliability/v3_soft_label_support_review")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "one_batch_smoke.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Wrote", os.path.join(out_dir, "one_batch_smoke.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
