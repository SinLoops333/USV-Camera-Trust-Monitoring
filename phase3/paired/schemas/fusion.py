"""Fusion-layer inputs: paired proposal + context + proposal-aligned features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from paired.schemas.context import ContextBranchOutput
from paired.schemas.proposal import BBox

SCHEMA_VERSION = "1.0"


@dataclass
class ProposalAlignedContextFeatures:
    """
    Hand-crafted proposal-aligned context (Phase N); replaceable by learned embeddings later.
    All fractions are [0,1] unless noted.
    """

    water_frac_inside_box: float
    water_frac_in_expanded_roi: float
    iou_water_mask_box: float
    expanded_roi_xyxy: Tuple[float, float, float, float]
    shoreline_distance_px: Optional[float] = None
    context_patch_path: Optional[str] = None
    tensor_placeholder_uri: Optional[str] = None
    feature_dict: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "water_frac_inside_box": self.water_frac_inside_box,
            "water_frac_in_expanded_roi": self.water_frac_in_expanded_roi,
            "iou_water_mask_box": self.iou_water_mask_box,
            "expanded_roi_xyxy": list(self.expanded_roi_xyxy),
            "shoreline_distance_px": self.shoreline_distance_px,
            "context_patch_path": self.context_patch_path,
            "tensor_placeholder_uri": self.tensor_placeholder_uri,
            "feature_dict": self.feature_dict,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProposalAlignedContextFeatures":
        er = d["expanded_roi_xyxy"]
        return ProposalAlignedContextFeatures(
            water_frac_inside_box=float(d["water_frac_inside_box"]),
            water_frac_in_expanded_roi=float(d["water_frac_in_expanded_roi"]),
            iou_water_mask_box=float(d["iou_water_mask_box"]),
            expanded_roi_xyxy=(float(er[0]), float(er[1]), float(er[2]), float(er[3])),
            shoreline_distance_px=float(d["shoreline_distance_px"]) if d.get("shoreline_distance_px") is not None else None,
            context_patch_path=d.get("context_patch_path"),
            tensor_placeholder_uri=d.get("tensor_placeholder_uri"),
            feature_dict={k: float(v) for k, v in (d.get("feature_dict") or {}).items()},
        )


@dataclass
class ProposalContextPair:
    """One proposal keyed to its frame context + aligned features."""

    frame_id: str
    proposal_index: int
    bbox: BBox
    context: ContextBranchOutput
    aligned: ProposalAlignedContextFeatures
    pair_meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "proposal_index": self.proposal_index,
            "bbox": self.bbox.to_dict(),
            "context": self.context.to_dict(),
            "aligned": self.aligned.to_dict(),
            "pair_meta": self.pair_meta,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProposalContextPair":
        return ProposalContextPair(
            frame_id=str(d["frame_id"]),
            proposal_index=int(d["proposal_index"]),
            bbox=BBox.from_dict(d["bbox"]),
            context=ContextBranchOutput.from_dict(d["context"]),
            aligned=ProposalAlignedContextFeatures.from_dict(d["aligned"]),
            pair_meta=dict(d.get("pair_meta") or {}),
        )


@dataclass
class FusionInput:
    """Batch of pairs for the fusion head (hand-crafted or learned features later)."""

    schema_version: str
    pairs: List[ProposalContextPair]
    fusion_meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pairs": [p.to_dict() for p in self.pairs],
            "fusion_meta": self.fusion_meta,
        }
