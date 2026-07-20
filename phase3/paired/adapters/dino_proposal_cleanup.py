"""Conservative post-processing for Grounding DINO proposal lists (nested / duplicate suppression).

Applied inside GroundingDinoHFAdapter so all consumers (offline export, live producer, adjudication
packet re-inference) share one proposal field. Class-aware and score-ordered: lower-scoring boxes are
dropped only when a higher-scoring same-class box already kept explains them via high IoU or strong
axis-aligned containment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from paired.schemas.proposal import ProposalRecord


def _area_xyxy(xyxy: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _intersection_xyxy(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return iw * ih


def _iou_xyxy(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> float:
    inter = _intersection_xyxy(a, b)
    if inter <= 0.0:
        return 0.0
    ua = _area_xyxy(a) + _area_xyxy(b) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _containment_strength(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> float:
    """inter / min(area_a, area_b) — high when the smaller box is almost entirely covered by overlap."""
    inter = _intersection_xyxy(a, b)
    if inter <= 0.0:
        return 0.0
    aa, ba = _area_xyxy(a), _area_xyxy(b)
    denom = min(aa, ba)
    return float(inter / denom) if denom > 0 else 0.0


def _norm_class(name: str) -> str:
    return (name or "").strip().lower()


@dataclass(frozen=True)
class DinoProposalCleanupConfig:
    enabled: bool = True
    require_same_class: bool = True
    # inter / min(area_i, area_j) — nested / almost-contained duplicate
    contain_min_ratio: float = 0.92
    # same-class near-duplicate (including large mutual overlap)
    duplicate_iou_min: float = 0.65
    # optional: ignore tiny boxes for containment rule only (pixels^2); 0 disables
    contain_min_area_px: float = 400.0

    @staticmethod
    def from_mapping(m: Optional[Dict[str, Any]]) -> "DinoProposalCleanupConfig":
        if not m:
            return DinoProposalCleanupConfig()
        return DinoProposalCleanupConfig(
            enabled=bool(m.get("enabled", True)),
            require_same_class=bool(m.get("require_same_class", True)),
            contain_min_ratio=float(m.get("contain_min_ratio", 0.92)),
            duplicate_iou_min=float(m.get("duplicate_iou_min", 0.65)),
            contain_min_area_px=float(m.get("contain_min_area_px", 400.0)),
        )


def apply_dino_proposal_cleanup(
    proposals: List[ProposalRecord],
    cfg: DinoProposalCleanupConfig,
) -> Tuple[List[ProposalRecord], Dict[str, Any]]:
    """
    Greedy filter: proposals must be sorted by descending score (typical DINO adapter output).
    Keeps a box unless a higher-scoring kept same-class box is a duplicate by IoU or containment.
    Returns renumbered ProposalRecords and a small stats dict for branch_meta.
    """
    n_raw = len(proposals)
    if not cfg.enabled or n_raw == 0:
        return list(proposals), {
            "enabled": bool(cfg.enabled),
            "n_raw": n_raw,
            "n_kept": n_raw,
            "n_suppressed": 0,
            "config": {
                "require_same_class": cfg.require_same_class,
                "contain_min_ratio": cfg.contain_min_ratio,
                "duplicate_iou_min": cfg.duplicate_iou_min,
                "contain_min_area_px": cfg.contain_min_area_px,
            },
        }

    kept: List[ProposalRecord] = []
    for p in proposals:
        pb = p.bbox.xyxy
        pa = _area_xyxy(pb)
        p_cls = _norm_class(p.bbox.class_name)
        drop = False
        for k in kept:
            if cfg.require_same_class and p_cls != _norm_class(k.bbox.class_name):
                continue
            kb = k.bbox.xyxy
            ka = _area_xyxy(kb)
            iou = _iou_xyxy(pb, kb)
            if iou >= cfg.duplicate_iou_min:
                drop = True
                break
            cs = _containment_strength(pb, kb)
            if cs >= cfg.contain_min_ratio:
                smaller_a = min(pa, ka)
                if cfg.contain_min_area_px > 0 and smaller_a < cfg.contain_min_area_px:
                    continue
                drop = True
                break
        if not drop:
            kept.append(p)

    n_kept = len(kept)
    out = [
        ProposalRecord(proposal_index=i, bbox=pr.bbox, meta=dict(pr.meta or {}))
        for i, pr in enumerate(kept)
    ]
    meta = {
        "enabled": True,
        "n_raw": n_raw,
        "n_kept": n_kept,
        "n_suppressed": n_raw - n_kept,
        "config": {
            "require_same_class": cfg.require_same_class,
            "contain_min_ratio": cfg.contain_min_ratio,
            "duplicate_iou_min": cfg.duplicate_iou_min,
            "contain_min_area_px": cfg.contain_min_area_px,
        },
    }
    return out, meta
