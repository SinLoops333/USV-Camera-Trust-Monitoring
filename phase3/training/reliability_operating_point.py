"""Load packaged Phase 5 reliability operating point (checkpoint + decision threshold)."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from training.common import load_config, resolve_path
from training.config_utils import merge_paired_stack_paths
from training.dataset import load_manifest_rows, split_rows_by_bag
from training.dataset_reliability import PairedReliabilityDataset, filter_rows_with_labels, load_reliability_labels
from training.features import handcrafted_fusion_input_dim, pair_to_handcrafted_fusion_vector
from training.model import ReliabilityFusionMLP
from paired.schemas.fusion import ProposalContextPair

# Canonical packaged default (Phase 3 active system). Runtime / batch scoring should use this
# unless explicitly overriding — avoids silent use of checkpoint_best.pt or t=0.5.
PACKAGED_ACTIVE_OPERATING_POINT_RELPATH = "configs/active_reliability_operating_point.json"


def packaged_phase3_root() -> str:
    """Repository root of `camera_phase3_restart` (parent of `training/`)."""
    return str(Path(__file__).resolve().parent.parent)


def default_active_operating_point_path(project_root: Optional[str] = None) -> str:
    root = project_root or packaged_phase3_root()
    return os.path.join(root, PACKAGED_ACTIVE_OPERATING_POINT_RELPATH)


def load_operating_point(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_project_root_for_operating_point(
    operating_point_path: str, data: Dict[str, Any], override: Optional[str] = None
) -> str:
    if override:
        return os.path.abspath(override)
    pr = data.get("project_root")
    if pr:
        return os.path.abspath(str(pr))
    p = Path(operating_point_path).resolve()
    if p.parent.name == "configs":
        return str(p.parent.parent)
    raise ValueError(
        "Could not infer project root: set 'project_root' in the operating point JSON, "
        "place the file under configs/, or pass an explicit project root."
    )


def resolve_under_root(root: str, rel_or_abs: str) -> str:
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.join(root, rel_or_abs)


def load_reliability_model_from_checkpoint(
    checkpoint_path: str, device: "torch.device",
) -> Tuple[ReliabilityFusionMLP, Dict[str, Any]]:
    ck = torch.load(checkpoint_path, map_location=device)
    cfg = ck.get("config") or {}
    hidden = int(cfg.get("hidden", 64))
    dropout = float(cfg.get("dropout", 0.2))
    in_dim = handcrafted_fusion_input_dim()
    model = ReliabilityFusionMLP(in_features=in_dim, hidden=hidden, dropout=dropout).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck


def probs_to_reliable(y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Binary reliable labels from predicted probabilities (same rule as training metrics)."""
    return (np.asarray(y_score, dtype=np.float64) >= float(threshold)).astype(np.int32)


def active_decision_threshold(data: Dict[str, Any]) -> float:
    pol = data.get("active_operating_policy") or {}
    return float(pol["decision_threshold"])


def active_threshold_criterion(data: Dict[str, Any]) -> str:
    pol = data.get("active_operating_policy") or {}
    return str(pol.get("default_threshold_criterion", ""))


def _stderr_packaged_runtime_banner(
    *,
    operating_point_path: str,
    checkpoint_path: str,
    packaged_checkpoint_criterion: str,
    checkpoint_payload_selection: str,
    threshold_criterion: str,
    decision_threshold: float,
    run_id: Optional[str],
) -> None:
    """One startup block on stderr so CLIs and future ROS wrappers show policy without extra config."""
    lines = [
        "[phase3_reliability] PackagedReliabilityRuntime startup",
        f"  operating_point: {operating_point_path}",
        f"  checkpoint: {checkpoint_path}",
        f"  packaged_checkpoint_selection_criterion: {packaged_checkpoint_criterion or '(unset)'}",
        f"  checkpoint_file.selection: {checkpoint_payload_selection or '(unset)'}",
        f"  threshold_criterion: {threshold_criterion or '(unset)'}",
        f"  decision_threshold: {decision_threshold}",
        f"  run_id: {run_id or '(none)'}",
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)


class PackagedReliabilityRuntime:
    """
    Single entry for inference-style scoring: loads PR-AUC checkpoint + calibrated threshold
    from the packaged operating point (default: configs/active_reliability_operating_point.json).

    Does not use checkpoint_best.pt (min BCE) or threshold 0.5 unless you bypass this class.
    """

    def __init__(
        self,
        operating_point_path: Optional[str] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        project_root: Optional[str] = None,
    ):
        op_path = operating_point_path or default_active_operating_point_path(project_root)
        op_path = op_path if os.path.isabs(op_path) else os.path.join(
            project_root or packaged_phase3_root(), op_path
        )
        self.operating_point_path = os.path.abspath(op_path)
        self.data = load_operating_point(self.operating_point_path)
        self.project_root = resolve_project_root_for_operating_point(
            self.operating_point_path, self.data, project_root
        )
        ck = resolve_under_root(self.project_root, self.data["checkpoint_path_relative"])
        self.checkpoint_path = os.path.abspath(ck)
        self.device = torch.device(device)
        self.model, self._checkpoint_payload = load_reliability_model_from_checkpoint(
            self.checkpoint_path, self.device
        )
        self.threshold = active_decision_threshold(self.data)
        self.threshold_criterion = active_threshold_criterion(self.data)
        self.run_id = self.data.get("run_id")
        self.packaged_checkpoint_selection_criterion = str(
            self.data.get("checkpoint_selection_criterion", "")
        )
        sel = str(self._checkpoint_payload.get("selection", ""))
        if sel and sel != "max_val_pr_auc":
            warnings.warn(
                f"Packaged checkpoint selection is {sel!r}; active policy expects max_val_pr_auc.",
                stacklevel=2,
            )
        _stderr_packaged_runtime_banner(
            operating_point_path=self.operating_point_path,
            checkpoint_path=self.checkpoint_path,
            packaged_checkpoint_criterion=self.packaged_checkpoint_selection_criterion,
            checkpoint_payload_selection=sel,
            threshold_criterion=self.threshold_criterion,
            decision_threshold=self.threshold,
            run_id=str(self.run_id) if self.run_id is not None else None,
        )

    @torch.no_grad()
    def forward_prob(self, x: np.ndarray) -> float:
        """Scalar p(reliable) from a single handcrafted fusion vector."""
        xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0).to(self.device)
        logit = self.model(xt)
        return float(torch.sigmoid(logit).squeeze(0).item())

    def decide_reliable(self, prob: float) -> bool:
        return bool(prob >= self.threshold)

    def predict_pair(self, pair: ProposalContextPair) -> Tuple[float, bool]:
        x = pair_to_handcrafted_fusion_vector(pair)
        p = self.forward_prob(x)
        return p, self.decide_reliable(p)

    def predict_aligned_json_file(self, aligned_json_path: str) -> Tuple[float, bool]:
        with open(aligned_json_path, "r", encoding="utf-8") as f:
            pair = ProposalContextPair.from_dict(json.load(f))
        return self.predict_pair(pair)


def build_val_loader_for_operating_point(
    data: Dict[str, Any], project_root: str, batch_size: Optional[int] = None
):
    """Validation DataLoader using phase5_train config from the operating point."""
    cfg_path = resolve_under_root(project_root, data["phase5_train_config_relative"])
    cfg = load_config(cfg_path)
    cfg.setdefault("project_root", project_root)
    cfg = merge_paired_stack_paths(cfg)
    root = cfg["project_root"]
    manifest = resolve_path(root, cfg["proposal_paired_manifest"])
    label_path = resolve_path(root, cfg["label_artifact"])
    label_by_key = load_reliability_labels(label_path)
    all_rows = load_manifest_rows(manifest)
    val_bags = set(cfg.get("val_bags", []))
    _train_rows, val_rows = split_rows_by_bag(all_rows, val_bags)
    val_rows = filter_rows_with_labels(val_rows, label_by_key)
    bs = int(batch_size if batch_size is not None else cfg.get("batch_size", 32))
    val_ds = PairedReliabilityDataset(root, val_rows, label_by_key)
    from torch.utils.data import DataLoader

    return DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0), cfg, val_rows


@torch.no_grad()
def collect_probabilities(
    model: ReliabilityFusionMLP, loader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    ys, probs = [], []
    for xb, yb, _wb in loader:
        xb = xb.to(device)
        logits = model(xb)
        p = torch.sigmoid(logits).cpu().numpy()
        ys.append(yb.numpy())
        probs.append(p)
    return np.concatenate(ys), np.concatenate(probs)
