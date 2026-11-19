"""Pure-math helpers for the empirical ab prior and rarity weights.

These are building blocks only. The offline script that streams the TRAINING
split through them and saves the result lives in `compute_prior.py`.

    p      : empirical ab distribution on a K x K grid (hard binning), sums to 1
    p_tilde: p smoothed with a Gaussian (so unseen-but-plausible colours get mass)
    w_k    : ((1 - gamma) * p_tilde_k + gamma / K^2)^-1, rescaled so sum_k p_tilde_k w_k = 1
"""
from __future__ import annotations

import torch


def hard_bin_counts(ab: torch.Tensor, K: int) -> torch.Tensor:
    """Count pixels per (a, b) bin. ab: (B, 2, H, W) normalised -> (K, K) float counts."""
    idx = ((ab + 1.0) / 2.0 * K).floor().long().clamp(0, K - 1)   # (B,2,H,W)
    flat = (idx[:, 0] * K + idx[:, 1]).reshape(-1)
    return torch.bincount(flat, minlength=K * K).reshape(K, K).double()


def gaussian_kernel_1d(sigma_bins: float, device=None, dtype=torch.float64) -> torch.Tensor:
    radius = max(1, int(round(3 * sigma_bins)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x ** 2) / (2 * sigma_bins ** 2))
    return k / k.sum()


def smooth_prior(counts: torch.Tensor, sigma_bins: float = 0.75) -> torch.Tensor:
    """Separable Gaussian smoothing of a (K, K) count/probability map; returns p_tilde (sums to 1).

    Zhang et al. smooth with sigma = 5 in ab units; our bins are 220/K wide
    (6.9 units at K=32), so ~0.75 bins is the equivalent default.
    """
    k = gaussian_kernel_1d(sigma_bins, counts.device, counts.dtype)
    r = (k.numel() - 1) // 2
    x = counts[None, None]                                         # (1,1,K,K)
    x = torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
    x = x[0, 0].clamp(min=0)
    return x / x.sum()


def rarity_weights(p_tilde: torch.Tensor, gamma: float = 0.5) -> torch.Tensor:
    """w_k ∝ ((1-gamma) p_tilde_k + gamma/K^2)^-1, normalised so sum_k p_tilde_k w_k = 1."""
    K2 = p_tilde.numel()
    w = 1.0 / ((1.0 - gamma) * p_tilde + gamma / K2)
    return w / (p_tilde * w).sum()
