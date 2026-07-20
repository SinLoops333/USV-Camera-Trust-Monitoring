"""Phase 5 trainable fusion (see docs/PHASE_5_PLAN.md, summaries/PHASE_5_STATUS.md)."""

from .features import (
    global_input_dim,
    handcrafted_fusion_input_dim,
    pair_target_iou,
    pair_to_global_input,
    pair_to_handcrafted_fusion_vector,
)
from .model import HeteroscedasticFusionMLP, ReliabilityFusionMLP, gaussian_nll_loss
from .reliability_operating_point import (
    PACKAGED_ACTIVE_OPERATING_POINT_RELPATH,
    PackagedReliabilityRuntime,
    default_active_operating_point_path,
)

__all__ = [
    "global_input_dim",
    "handcrafted_fusion_input_dim",
    "pair_to_global_input",
    "pair_to_handcrafted_fusion_vector",
    "pair_target_iou",
    "HeteroscedasticFusionMLP",
    "ReliabilityFusionMLP",
    "gaussian_nll_loss",
    "PACKAGED_ACTIVE_OPERATING_POINT_RELPATH",
    "PackagedReliabilityRuntime",
    "default_active_operating_point_path",
]
