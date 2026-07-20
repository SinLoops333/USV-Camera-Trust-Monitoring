"""
Fusion head scaffold: consumes fixed-size handcrafted vectors today; learned embeddings later.

Keep tensor shapes localized here so backbone swaps do not touch this module's *interface*.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

from paired.schemas.fusion import ProposalContextPair

# R3 high-consistency IoU floor from proxy label specs (v2.x); used only to shape
# interaction features so the head can learn the "below R3 IoU but strong water context" regime.
_RELIABILITY_PROXY_R3_IOU_GTE = 0.012


def pair_to_feature_vector(pair: ProposalContextPair) -> np.ndarray:
    """Hand-crafted fusion feature (deterministic; for baselines and tests)."""
    b = pair.bbox
    a = pair.aligned
    x1, y1, x2, y2 = b.xyxy
    bw = max(1e-6, x2 - x1)
    bh = max(1e-6, y2 - y1)
    wf = float(a.water_frac_inside_box)
    iou = float(a.iou_water_mask_box)
    iou_c = float(np.clip(iou, 0.0, 1.0))
    r3 = _RELIABILITY_PROXY_R3_IOU_GTE
    iou_deficit = max(0.0, r3 - iou)
    vec = np.array(
        [
            b.score,
            float(b.class_id),
            bw,
            bh,
            float(bw * bh),
            wf,
            a.water_frac_in_expanded_roi,
            iou,
            float(a.shoreline_distance_px) if a.shoreline_distance_px is not None else -1.0,
            float(pair.context.summary.water_area_frac),
        ],
        dtype=np.float32,
    )
    for v in a.feature_dict.values():
        vec = np.append(vec, np.float32(v))
    # Context–geometry interactions (Phase 5): separate high in-box water + weak mask overlap
    # from low-IoU dry-box negatives without changing proposal/context branches.
    inter = np.array(
        [
            wf * (1.0 - iou_c),
            wf * iou_deficit,
            float(b.score) * wf * min(1.0, iou_deficit / r3),
        ],
        dtype=np.float32,
    )
    return np.concatenate([vec, inter])


def handcrafted_pair_feature_dim() -> int:
    """Dimension of `pair_to_feature_vector` for a default `feature_dict` (one key)."""
    return 14  # 10 base + one feature_dict + 3 interaction terms


if torch is not None and nn is not None:

    class FusionHead(nn.Module):
        """
        Placeholder MLP. Later: replace `in_features` when learned proposal/context towers exist.
        Training loop intentionally deferred.
        """

        def __init__(self, in_features: int = 14, hidden: int = 32, out_features: int = 8):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, out_features),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
            return self.net(x)

        @staticmethod
        def from_pairs(pairs: List[ProposalContextPair], device: str = "cpu") -> "torch.Tensor":
            mat = np.stack([pair_to_feature_vector(p) for p in pairs], axis=0)
            return torch.from_numpy(mat).to(device=device, dtype=torch.float32)

else:  # pragma: no cover

    class FusionHead:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError("FusionHead requires PyTorch")
