"""Weighted squared Hellinger distance between (batches of) K x K histograms.

    D_w(h, h_hat) = 1/2 * sum_k w_k * ( sqrt(h_k + eps) - sqrt(h_hat_k + eps) )^2

`eps` sits INSIDE the square root. Without it, d sqrt(x)/dx = 1/(2 sqrt(x)) is
infinite at empty bins (x = 0) and training produces NaNs. With eps = 1e-8 the
derivative is bounded by 1/(2*1e-4) = 5000, which is finite but large, so the
loss is paired with a small lambda_h (and gradient clipping if needed).
"""
from __future__ import annotations

from typing import Optional

import torch


def weighted_sq_hellinger(h: torch.Tensor, h_hat: torch.Tensor,
                          w: Optional[torch.Tensor] = None,
                          eps: float = 1e-8) -> torch.Tensor:
    """Distance over the last two (K, K) dims.

    Args:
        h, h_hat: (..., K, K) histograms (target, prediction), each summing to 1.
        w:        (K, K) bin weights, or None for plain (unweighted) Hellinger.
    Returns:
        (...,) tensor of distances, one per histogram.
    """
    diff = torch.sqrt(h + eps) - torch.sqrt(h_hat + eps)
    sq = diff ** 2
    if w is not None:
        sq = sq * w
    return 0.5 * sq.sum(dim=(-2, -1))
