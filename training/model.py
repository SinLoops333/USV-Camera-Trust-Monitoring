"""First trainable fusion MLP with heteroscedastic (mean + log-variance) output."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def gaussian_nll_loss(pred_mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1D Gaussian NLL per element; mean reduction."""
    log_var = torch.clamp(log_var, -10.0, 10.0)
    inv_var = torch.exp(-log_var)
    return 0.5 * (inv_var * (target - pred_mean) ** 2 + log_var).mean()


class HeteroscedasticFusionMLP(nn.Module):
    """
    Predictive mean and log-variance for scalar regression (IoU target).
    Optional dropout enables cheap MC epistemic experiments when used at eval with dropout on.
    """

    def __init__(self, in_features: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        d = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(d),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(d),
        )
        self.head_mean = nn.Linear(hidden, 1)
        self.head_logvar = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.head_mean(h).squeeze(-1)
        logv = self.head_logvar(h).squeeze(-1)
        return mu, logv


class ReliabilityFusionMLP(nn.Module):
    """
    Primary Phase 5 head: reliability logit p(r=1|x).
    Dropout stays in the trunk for training and for MC-dropout inference (model.train() + repeats).
    """

    def __init__(self, in_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        d = float(dropout)
        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(d),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(d),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x)).squeeze(-1)
