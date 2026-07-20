#!/usr/bin/env python3
"""Phase 5 AUXILIARY: heteroscedastic IoU regression (pretext baseline)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.common import load_config, resolve_path, set_seed
from training.config_utils import merge_paired_stack_paths
from training.dataset import PairedFusionDataset, load_manifest_rows, split_rows_by_bag
from training.features import global_input_dim
from training.model import HeteroscedasticFusionMLP, gaussian_nll_loss


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    nlls, abs_err = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        mu, logv = model(xb)
        nlls.append(gaussian_nll_loss(mu, logv, yb).item())
        abs_err.append(torch.mean(torch.abs(mu - yb)).item())
    return {"nll": float(np.mean(nlls)), "mae": float(np.mean(abs_err))}


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    nlls, abs_err = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        opt.zero_grad(set_to_none=True)
        mu, logv = model(xb)
        loss = gaussian_nll_loss(mu, logv, yb)
        loss.backward()
        opt.step()
        nlls.append(loss.item())
        abs_err.append(torch.mean(torch.abs(mu.detach() - yb)).item())
    return {"nll": float(np.mean(nlls)), "mae": float(np.mean(abs_err))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "phase5_iou_baseline.yaml"))
    args = ap.parse_args()

    cfg = load_config(args.config if os.path.isabs(args.config) else os.path.join(_ROOT, args.config))
    cfg.setdefault("project_root", _ROOT)
    cfg = merge_paired_stack_paths(cfg)

    root = cfg["project_root"]
    set_seed(int(cfg.get("seed", 42)))

    manifest = resolve_path(root, cfg["proposal_paired_manifest"])
    all_rows = load_manifest_rows(manifest)
    val_bags = set(cfg.get("val_bags", []))
    train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    if not train_rows or not val_rows:
        print("train_rows or val_rows empty — check val_bags vs manifest", file=sys.stderr)
        return 1

    run_id = cfg.get("run_id") or time.strftime("run_%Y%m%d_%H%M%S")
    out_root = resolve_path(root, cfg.get("output_dir", "outputs/phase5_iou_baseline"))
    run_dir = os.path.join(out_root, run_id)
    os.makedirs(run_dir, exist_ok=True)

    bs = int(cfg.get("batch_size", 32))
    train_ds = PairedFusionDataset(root, train_rows)
    val_ds = PairedFusionDataset(root, val_rows)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    device = torch.device(cfg.get("device", "cpu"))
    in_dim = global_input_dim()
    model = HeteroscedasticFusionMLP(
        in_features=in_dim,
        hidden=int(cfg.get("hidden", 64)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))

    best_val = float("inf")
    best_mae_at_best: float = float("nan")
    best_path = os.path.join(run_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    epochs = int(cfg.get("epochs", 50))

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for epoch in range(1, epochs + 1):
            tr = train_one_epoch(model, train_loader, opt, device)
            va = evaluate(model, val_loader, device)
            rec = {"epoch": epoch, "task": "iou_baseline", "train": tr, "val": va}
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(
                f"[iou_baseline] epoch {epoch:03d}  train nll {tr['nll']:.4f} mae {tr['mae']:.4f}  |  "
                f"val nll {va['nll']:.4f} mae {va['mae']:.4f}"
            )
            if va["nll"] < best_val:
                best_val = va["nll"]
                best_mae_at_best = va["mae"]
                torch.save(
                    {
                        "epoch": epoch,
                        "task": "iou_baseline",
                        "model_state": model.state_dict(),
                        "val_nll": va["nll"],
                        "val_mae": va["mae"],
                        "config": cfg,
                    },
                    best_path,
                )

    summary = {
        "task": "iou_baseline",
        "run_id": run_id,
        "best_val_nll": best_val,
        "best_val_mae": best_mae_at_best,
        "checkpoint": best_path,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "val_bags": sorted(val_bags),
        "branch_stack": cfg.get("branch_stack"),
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print(f"Wrote {best_path}  best val NLL {best_val:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
