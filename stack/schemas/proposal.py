"""Standardized proposal-branch output (detector-agnostic schema)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_VERSION = "1.0"


@dataclass
class BBox:
    """Axis-aligned box in pixel coordinates (same frame as source image)."""

    xyxy: Tuple[float, float, float, float]
    score: float
    class_id: int
    class_name: str = ""
    logits: Optional[List[float]] = None
    track_id: Optional[int] = None
    prev_frame_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["xyxy"] = list(self.xyxy)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "BBox":
        t = d["xyxy"]
        return BBox(
            xyxy=(float(t[0]), float(t[1]), float(t[2]), float(t[3])),
            score=float(d["score"]),
            class_id=int(d["class_id"]),
            class_name=str(d.get("class_name", "")),
            logits=[float(x) for x in d["logits"]] if d.get("logits") else None,
            track_id=int(d["track_id"]) if d.get("track_id") is not None else None,
            prev_frame_ref=d.get("prev_frame_ref"),
        )


@dataclass
class ProposalRecord:
    """One detection; use `proposal_index` to key within a frame."""

    proposal_index: int
    bbox: BBox
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"proposal_index": self.proposal_index, "bbox": self.bbox.to_dict(), "meta": self.meta}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProposalRecord":
        return ProposalRecord(
            proposal_index=int(d["proposal_index"]),
            bbox=BBox.from_dict(d["bbox"]),
            meta=dict(d.get("meta") or {}),
        )


@dataclass
class ProposalBranchOutput:
    """
    One frame's worth of proposal-branch output.
    `branch_impl` names the adapter (e.g. yolo11, yolo26); swap without changing this schema.
    """

    schema_version: str
    branch_impl: str
    frame_id: str
    bag_id: str
    timestamp_sec: float
    image_width: int
    image_height: int
    source_frame_path: str
    proposals: List[ProposalRecord]
    branch_meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "branch_impl": self.branch_impl,
            "frame_id": self.frame_id,
            "bag_id": self.bag_id,
            "timestamp_sec": self.timestamp_sec,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "source_frame_path": self.source_frame_path,
            "proposals": [p.to_dict() for p in self.proposals],
            "branch_meta": self.branch_meta,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProposalBranchOutput":
        return ProposalBranchOutput(
            schema_version=str(d.get("schema_version", SCHEMA_VERSION)),
            branch_impl=str(d["branch_impl"]),
            frame_id=str(d["frame_id"]),
            bag_id=str(d["bag_id"]),
            timestamp_sec=float(d["timestamp_sec"]),
            image_width=int(d["image_width"]),
            image_height=int(d["image_height"]),
            source_frame_path=str(d["source_frame_path"]),
            proposals=[ProposalRecord.from_dict(p) for p in d.get("proposals", [])],
            branch_meta=dict(d.get("branch_meta") or {}),
        )
