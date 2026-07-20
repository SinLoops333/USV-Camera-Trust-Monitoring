"""Standardized context-branch output (segmentation / scene prior — implementation-agnostic)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "1.0"


@dataclass
class MaskReference:
    """Pointer to stored mask asset (format is implementation-defined)."""

    path: str
    format: str = "png_u8"
    encoding: str = "mono8_water_255"


@dataclass
class ContextSummary:
    """Frame-level context statistics (extensible)."""

    water_area_frac: float = 0.0
    otsu_thr: Optional[float] = None
    shoreline_row_approx: Optional[int] = None
    dominant_non_water_frac: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ContextSummary":
        return ContextSummary(
            water_area_frac=float(d.get("water_area_frac", 0.0)),
            otsu_thr=float(d["otsu_thr"]) if d.get("otsu_thr") is not None else None,
            shoreline_row_approx=int(d["shoreline_row_approx"]) if d.get("shoreline_row_approx") is not None else None,
            dominant_non_water_frac=float(d["dominant_non_water_frac"])
            if d.get("dominant_non_water_frac") is not None
            else None,
            extra=dict(d.get("extra") or {}),
        )


@dataclass
class ContextBranchOutput:
    """
    One frame's context-branch output.
    For ADE/SegFormer-style branches, put per-class summaries in `branch_meta` or `summary.extra`.
    """

    schema_version: str
    branch_impl: str
    frame_id: str
    bag_id: str
    timestamp_sec: float
    source_frame_path: str
    mask: Optional[MaskReference]
    summary: ContextSummary
    branch_meta: Dict[str, Any] = field(default_factory=dict)
    semantic_class_histogram: Optional[List[List[Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "branch_impl": self.branch_impl,
            "frame_id": self.frame_id,
            "bag_id": self.bag_id,
            "timestamp_sec": self.timestamp_sec,
            "source_frame_path": self.source_frame_path,
            "mask": asdict(self.mask) if self.mask else None,
            "summary": self.summary.to_dict(),
            "branch_meta": self.branch_meta,
            "semantic_class_histogram": self.semantic_class_histogram,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ContextBranchOutput":
        mr = d.get("mask")
        mask_ref = MaskReference(**mr) if mr else None
        return ContextBranchOutput(
            schema_version=str(d.get("schema_version", SCHEMA_VERSION)),
            branch_impl=str(d["branch_impl"]),
            frame_id=str(d["frame_id"]),
            bag_id=str(d["bag_id"]),
            timestamp_sec=float(d["timestamp_sec"]),
            source_frame_path=str(d["source_frame_path"]),
            mask=mask_ref,
            summary=ContextSummary.from_dict(d.get("summary") or {}),
            branch_meta=dict(d.get("branch_meta") or {}),
            semantic_class_histogram=d.get("semantic_class_histogram"),
        )
