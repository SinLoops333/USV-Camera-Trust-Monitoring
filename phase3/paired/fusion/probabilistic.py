"""
Paper-style probabilistic extension — HOOKS ONLY (no training, no calibrated variance yet).

Intended integration points (documented in docs/PROBABILISTIC_EXTENSION.md):
- Proposal branch: mean/variance on box regression and/or class logits.
- Fusion head: sampling / MC dropout / Gaussian fusion (deferred).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class GaussianStub:
    """Placeholder for mean + variance tensors (not populated in this phase)."""

    mean: Any
    variance: Any


class ProbabilisticExtensionStub(ABC):
    """Subclass when implementing uncertainty; keeps call sites stable."""

    @abstractmethod
    def proposal_predict_with_uncertainty(self, *args: Any, **kwargs: Any) -> Tuple[Any, Optional[GaussianStub]]:
        """Future: detector returns boxes + second-moment estimates."""
        ...

    @abstractmethod
    def fusion_sample(self, fusion_input_batch: Any, n_samples: int) -> Any:
        """Future: perturb proposals / logits during fusion training."""
        ...


class NotImplementedProbabilistic(ProbabilisticExtensionStub):
    """Explicit opt-in placeholder."""

    def proposal_predict_with_uncertainty(self, *args: Any, **kwargs: Any) -> Tuple[Any, Optional[GaussianStub]]:
        raise NotImplementedError("Uncertainty-aware proposal branch — Phase N")

    def fusion_sample(self, fusion_input_batch: Any, n_samples: int) -> Any:
        raise NotImplementedError("Fusion sampling hooks — Phase N")


def register_uncertainty_hooks(registry: Dict[str, Any]) -> None:
    """Document-only: fusion training will register callables here."""
    registry.setdefault("proposal_var_head", None)
    registry.setdefault("class_logit_var_head", None)
    registry.setdefault("fusion_mc_dropout", False)
    registry.setdefault("proposal_perturbation_sigma", None)
