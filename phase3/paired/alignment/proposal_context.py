"""Proposal-aligned context features from a binary water mask + box."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from paired.schemas.fusion import ProposalAlignedContextFeatures
from paired.schemas.proposal import BBox


def _clip_xyxy(xyxy: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    x1 = int(max(0, min(w - 1, round(x1))))
    y1 = int(max(0, min(h - 1, round(y1))))
    x2 = int(max(0, min(w, round(x2))))
    y2 = int(max(0, min(h, round(y2))))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def _expand_xyxy(
    xyxy: Tuple[float, float, float, float], w: int, h: int, ratio: float
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = (x2 - x1) * ratio
    bh = (y2 - y1) * ratio
    nx1 = cx - bw / 2
    ny1 = cy - bh / 2
    nx2 = cx + bw / 2
    ny2 = cy + bh / 2
    return _clip_xyxy((nx1, ny1, nx2, ny2), w, h)


def _water_frac_in_rect(water_u8: np.ndarray, rect: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = rect
    crop = water_u8[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(np.mean(crop > 0))


def _iou_box_water(water_u8: np.ndarray, rect: Tuple[int, int, int, int]) -> float:
    """Approximate IoU between axis-aligned box and water mask (inter / union on pixel grid)."""
    x1, y1, x2, y2 = rect
    h, w = water_u8.shape
    box_mask = np.zeros((h, w), dtype=np.uint8)
    box_mask[y1:y2, x1:x2] = 255
    wm = (water_u8 > 0).astype(np.uint8) * 255
    inter = np.logical_and(box_mask > 0, wm > 0).sum()
    union = np.logical_or(box_mask > 0, wm > 0).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def _shoreline_distance_to_box(
    water_u8: np.ndarray, rect: Tuple[int, int, int, int]
) -> Optional[float]:
    """Vertical distance from box center row to approximate shoreline row (pixels)."""
    water = water_u8 > 0
    h = water.shape[0]
    frac = water.mean(axis=1)
    shore = None
    for i in range(h - 2, 1, -1):
        if frac[i] < 0.5 <= frac[i + 1]:
            shore = float(i)
            break
    if shore is None:
        return None
    _, y1, _, y2 = rect
    cy = 0.5 * (y1 + y2)
    return abs(cy - shore)


def compute_proposal_aligned_context(
    water_u8: np.ndarray,
    bbox: BBox,
    *,
    expand_ratio: float = 1.35,
    patch_dir: Optional[str] = None,
    frame_id: str = "",
    proposal_index: int = 0,
) -> ProposalAlignedContextFeatures:
    h, w = water_u8.shape[:2]
    xyxy = bbox.xyxy
    rect = _clip_xyxy(xyxy, w, h)
    exp = _expand_xyxy(xyxy, w, h, expand_ratio)

    wf_in = _water_frac_in_rect(water_u8, rect)
    wf_exp = _water_frac_in_rect(water_u8, exp)
    iou = _iou_box_water(water_u8, rect)
    shore_d = _shoreline_distance_to_box(water_u8, rect)

    patch_path = None
    if patch_dir:
        os.makedirs(patch_dir, exist_ok=True)
        x1, y1, x2, y2 = exp
        crop = water_u8[y1:y2, x1:x2]
        patch_path = os.path.join(patch_dir, f"{frame_id}_p{proposal_index:03d}_roi.png")
        cv2.imwrite(patch_path, crop)

    fd: Dict[str, float] = {
        "box_area_frac_of_frame": float((rect[2] - rect[0]) * (rect[3] - rect[1]) / max(1, w * h)),
    }

    return ProposalAlignedContextFeatures(
        water_frac_inside_box=wf_in,
        water_frac_in_expanded_roi=wf_exp,
        iou_water_mask_box=iou,
        expanded_roi_xyxy=tuple(float(x) for x in exp),
        shoreline_distance_px=shore_d,
        context_patch_path=patch_path,
        tensor_placeholder_uri=None,
        feature_dict=fd,
    )
