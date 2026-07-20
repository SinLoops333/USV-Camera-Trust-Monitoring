"""Abstract proposal branch — implement per detector family."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from paired.schemas.proposal import ProposalBranchOutput


class ProposalBranchAdapter(ABC):
    """Stable interface; swap YOLO11 ↔ YOLO26 ↔ Grounding DINO ↔ future detectors via proposal_factory."""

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
        **kwargs: Any,
    ) -> ProposalBranchOutput:
        ...

    @abstractmethod
    def get_default_branch_meta(self) -> Dict[str, Any]:
        ...
