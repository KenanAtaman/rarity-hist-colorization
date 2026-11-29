"""Rarity-weighted multi-scale histogram loss  L_hist  (proposal Eq. 2-3).

    L_hist = D_w(h, h_hat) + (beta / P) * sum_{p=1..P} D_w(h^(p), h_hat^(p))

where h is the whole-image histogram and h^(p) are the P = grid*grid patch
histograms. Ablation switches (all constructor arguments):

    w=None            -> unweighted Hellinger  (rarity weighting OFF)
    multiscale=False  -> global term only
    grid=4 or 8       -> number of patches P = grid^2
    K, sigma, eps, beta
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .hellinger import weighted_sq_hellinger
from .soft_hist import soft_histograms


class RarityHistLoss(nn.Module):
    def __init__(self, K: int = 32, sigma: float = 0.75, grid: int = 4,
                 multiscale: bool = True, beta: float = 1.0, eps: float = 1e-8,
                 w: Optional[torch.Tensor] = None):
        super().__init__()
        self.K, self.sigma, self.grid = K, sigma, grid
        self.multiscale, self.beta, self.eps = multiscale, beta, eps
        if w is not None:
            assert w.shape == (K, K), f"w must be ({K},{K}), got {tuple(w.shape)}"
            self.register_buffer("w", w.float())   # moves with .to(device), not trained
        else:
            self.w = None

    def forward(self, ab_pred: torch.Tensor, ab_gt: torch.Tensor) -> torch.Tensor:
        """ab_pred, ab_gt: (B, 2, H, W) normalised ab. Returns a scalar loss."""
        # The patch grid covers the global case too: global hist = mean of patch hists.
        g = self.grid if self.multiscale else 1

        with torch.no_grad():                              # target needs no gradient
            h_gt = soft_histograms(ab_gt, self.K, self.sigma, g)
        h_pr = soft_histograms(ab_pred, self.K, self.sigma, g)     # (B, g*g, K, K)

        if not self.multiscale:
            d = weighted_sq_hellinger(h_gt[:, 0], h_pr[:, 0], self.w, self.eps)
            return d.mean()

        # Global term: whole-image histogram = average of the equal-sized patches.
        d_glob = weighted_sq_hellinger(h_gt.mean(1), h_pr.mean(1), self.w, self.eps)
        # Local term: one distance per patch, averaged over the P patches.
        d_loc = weighted_sq_hellinger(h_gt, h_pr, self.w, self.eps).mean(1)
        return (d_glob + self.beta * d_loc).mean()          # mean over the batch


def build_hist_loss(cfg) -> Optional[RarityHistLoss]:
    """Build the histogram loss from a Config, or None if lambda_h == 0 (vanilla).

    With cfg.rarity=True the cached prior (computed offline on the TRAIN split) is
    loaded; its K must match cfg.K. With cfg.rarity=False, w = None (plain Hellinger).
    """
    if cfg.lambda_h <= 0:
        return None
    w = None
    if cfg.rarity:
        import numpy as np
        prior = np.load(cfg.prior_path)
        w = torch.from_numpy(prior["w_k"])
        if w.shape != (cfg.K, cfg.K):
            raise ValueError(f"{cfg.prior_path} has K={w.shape[0]}, but cfg.K={cfg.K}")
        if not torch.isfinite(w).all():         # e.g. gamma = 0: w = 1/p_tilde is inf on empty bins
            raise ValueError(f"{cfg.prior_path} has non-finite rarity weights (gamma={cfg.gamma})")
    return RarityHistLoss(K=cfg.K, sigma=cfg.sigma, grid=cfg.grid,
                          multiscale=cfg.multiscale, beta=cfg.beta, eps=cfg.eps, w=w)
