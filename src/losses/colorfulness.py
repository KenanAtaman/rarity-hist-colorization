"""Baseline (3): DDColor-style colourfulness loss (Kang et al., ICCV 2023).

DDColor maximises the Hasler & Susstrunk (2003) colourfulness metric of the output:

    rg = R - G,  yb = 0.5 (R + G) - B
    C  = sqrt(std(rg)^2 + std(yb)^2) + 0.3 * sqrt(mean(rg)^2 + mean(yb)^2)    (RGB in 0..255)

and uses  L_col = 1 - C / C_NORM  so that more colourful output => lower loss.
The same metric (without the loss wrapper) is reused in evaluation.
"""
from __future__ import annotations

import torch

C_NORM = 100.0   # typical colourfulness of natural photos is ~30-60; 100 keeps L_col in ~[0.4, 1]


def colorfulness(rgb: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """rgb: (B,3,H,W) in [0,1] -> (B,) Hasler-Susstrunk colourfulness (0..255 scale). Differentiable."""
    x = rgb * 255.0
    r, g, b = x[:, 0].flatten(1), x[:, 1].flatten(1), x[:, 2].flatten(1)
    rg, yb = r - g, 0.5 * (r + g) - b
    std = torch.sqrt(rg.var(dim=1, unbiased=False) + yb.var(dim=1, unbiased=False) + eps)
    mean = torch.sqrt(rg.mean(1) ** 2 + yb.mean(1) ** 2 + eps)
    return std + 0.3 * mean


def colorfulness_loss(rgb_pred: torch.Tensor) -> torch.Tensor:
    return (1.0 - colorfulness(rgb_pred) / C_NORM).mean()
