"""Construct ProposalBranchAdapter from paired_stack `proposal_branch` config."""

from __future__ import annotations

import os
from typing import Any, Dict

from paired.adapters.grounding_dino_hf import GroundingDinoHFAdapter
from paired.adapters.proposal_base import ProposalBranchAdapter
from paired.adapters.yolo_ultralytics import YOLOUltralyticsAdapter


def load_proposal_adapter(prop_cfg: Dict[str, Any], project_root: str, device: str) -> ProposalBranchAdapter:
    impl = str(prop_cfg.get("impl", "yolo11"))

    if impl in ("yolo11", "yolo26"):
        weights = prop_cfg["weights_rel"]
        wpath = weights if os.path.isabs(weights) else os.path.join(project_root, weights)
        return YOLOUltralyticsAdapter(
            branch_impl=impl,
            weights_path=wpath,
            conf=float(prop_cfg.get("conf", 0.25)),
            iou=float(prop_cfg.get("iou", 0.45)),
            imgsz=int(prop_cfg.get("imgsz", 640)),
            device=device,
        )

    if impl == "grounding_dino":
        gd = dict(prop_cfg.get("grounding_dino") or {})
        cleanup = gd.pop("proposal_cleanup", None)
        return GroundingDinoHFAdapter(
            branch_impl="grounding_dino",
            model_id=str(gd.get("model_id", "IDEA-Research/grounding-dino-tiny")),
            text_prompt=str(gd.get("text_prompt", "object .")),
            device=device,
            box_threshold=float(gd.get("box_threshold", 0.25)),
            text_threshold=float(gd.get("text_threshold", 0.25)),
            max_proposals_per_frame=int(gd.get("max_proposals_per_frame", 50)),
            proposal_cleanup=cleanup,
        )

    raise ValueError(f"Unknown proposal_branch.impl: {impl!r} (supported: yolo11, yolo26, grounding_dino)")
