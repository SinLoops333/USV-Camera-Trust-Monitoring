"""
Phase 5 feature builders.

- `pair_to_global_input` — auxiliary IoU baseline only (no local mask overlap in x).
- `pair_to_handcrafted_fusion_vector` — PRIMARY reliability path: full paired handcrafted
  vector (same construction as `paired.fusion.fusion_head.pair_to_feature_vector`).
"""

from __future__ import annotations

import numpy as np

from paired.fusion.fusion_head import handcrafted_pair_feature_dim, pair_to_feature_vector
from paired.schemas.fusion import ProposalContextPair

# YOLO COCO: class ids are typically 0..79
_GLOBAL_CLASS_NORM = 80.0


def global_input_dim() -> int:
    return 7


def handcrafted_fusion_input_dim() -> int:
    """Handcrafted proposal+context fusion dim (default alignment.feature_dict)."""
    return handcrafted_pair_feature_dim()


def pair_to_handcrafted_fusion_vector(pair: ProposalContextPair) -> np.ndarray:
    """Deterministic paired features for the primary reliability classifier."""
    return pair_to_feature_vector(pair).astype(np.float32)


def pair_to_global_input(pair: ProposalContextPair) -> np.ndarray:
    b = pair.bbox
    x1, y1, x2, y2 = b.xyxy
    bw = max(1e-6, float(x2 - x1))
    bh = max(1e-6, float(y2 - y1))
    area = bw * bh
    box_area_frac = float(pair.aligned.feature_dict.get("box_area_frac_of_frame", 0.0))
    water_area_frac = float(pair.context.summary.water_area_frac)
    return np.array(
        [
            float(b.score),
            float(b.class_id) / _GLOBAL_CLASS_NORM,
            np.log(bw),
            np.log(bh),
            np.log(area),
            box_area_frac,
            water_area_frac,
        ],
        dtype=np.float32,
    )


def pair_target_iou(pair: ProposalContextPair) -> float:
    return float(pair.aligned.iou_water_mask_box)
