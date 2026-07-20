"""MC dropout: stochastic forward passes for predictive mean / variance (epistemic proxy)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def mc_dropout_probs(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int,
    *,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run `n_samples` forward passes with dropout **enabled** (caller's responsibility: model.train()).
    Returns (mean_prob, var_prob) per element of batch.
    """
    was_training = model.training
    model.train()
    probs = []
    x = x.to(device)
    for _ in range(int(n_samples)):
        logits = model(x)
        probs.append(torch.sigmoid(logits))
    stacked = torch.stack(probs, dim=0)
    mean_p = stacked.mean(dim=0)
    var_p = stacked.var(dim=0, unbiased=False)
    model.train(was_training)
    return mean_p, var_p
