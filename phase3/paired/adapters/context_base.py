"""Abstract context branch — implement per segmenter / scene model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from paired.schemas.context import ContextBranchOutput


class ContextBranchAdapter(ABC):
    """Stable interface; swap legacy_waterseg ↔ SegFormer ↔ Mask2Former here only."""

    branch_impl: str

    @abstractmethod
    def predict_frame(
        self,
        bgr: np.ndarray,
        *,
        frame_id: str,
        bag_id: str,
        timestamp_sec: float,
        source_frame_path: str,
        mask_dir: str,
        **kwargs: Any,
    ) -> ContextBranchOutput:
        ...

    @abstractmethod
    def load_water_binary_mask(self, context: ContextBranchOutput) -> np.ndarray:
        """Return HxW uint8 water mask (255=water) from stored reference, if applicable."""
        ...
