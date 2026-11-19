"""Differentiable sRGB <-> CIELAB (D65) in pure PyTorch.

Everything works on tensors shaped (B, 3, H, W) and is autograd-friendly, so the
same code is used for data loading, the colorfulness loss and evaluation.

Normalised convention used across the whole project (see `normalize_lab`):
    L_n  = L / 50 - 1      in [-1, 1]
    ab_n = ab / 110        approximately in [-1, 1]
The generator ends with tanh, so its output lives in the same range as ab_n.
"""
from __future__ import annotations

import torch

# sRGB (linear) -> XYZ, D65 white point
_RGB2XYZ = torch.tensor(
    [[0.4124564, 0.3575761, 0.1804375],
     [0.2126729, 0.7151522, 0.0721750],
     [0.0193339, 0.1191920, 0.9503041]]
)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
_DELTA = 6.0 / 29.0

L_SCALE, L_SHIFT = 50.0, 1.0   # L_n = L / 50 - 1
AB_SCALE = 110.0               # ab_n = ab / 110


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    # torch.where with clamped branches keeps gradients finite for both branches
    c = c.clamp(0.0, 1.0)
    low = c / 12.92
    high = ((c.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4
    return torch.where(c <= 0.04045, low, high)


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    low = c * 12.92
    high = 1.055 * c.clamp(min=0.0031308) ** (1 / 2.4) - 0.055
    return torch.where(c <= 0.0031308, low, high)


def _f(t: torch.Tensor) -> torch.Tensor:
    # cube root with a linear tail near 0 (avoids infinite gradient at t = 0)
    cube = t.clamp(min=_DELTA ** 3) ** (1.0 / 3.0)
    lin = t / (3 * _DELTA ** 2) + 4.0 / 29.0
    return torch.where(t > _DELTA ** 3, cube, lin)


def _f_inv(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _DELTA, t ** 3, 3 * _DELTA ** 2 * (t - 4.0 / 29.0))


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """rgb in [0,1], (B,3,H,W) -> Lab (B,3,H,W); L in [0,100], a/b ~ [-110,110]."""
    m = _RGB2XYZ.to(rgb)
    white = _WHITE.to(rgb).view(1, 3, 1, 1)
    lin = _srgb_to_linear(rgb)
    xyz = torch.einsum("xc,bchw->bxhw", m, lin) / white
    fx, fy, fz = _f(xyz).unbind(dim=1)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return torch.stack([L, a, b], dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Lab (B,3,H,W) -> rgb in [0,1] (out-of-gamut colours are clipped)."""
    L, a, b = lab.unbind(dim=1)
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    white = _WHITE.to(lab).view(1, 3, 1, 1)
    xyz = _f_inv(torch.stack([fx, fy, fz], dim=1)) * white
    m_inv = torch.linalg.inv(_RGB2XYZ.to(lab))
    lin = torch.einsum("cx,bxhw->bchw", m_inv, xyz)
    return _linear_to_srgb(lin)


def normalize_lab(lab: torch.Tensor):
    """Lab (B,3,H,W) -> (L_n (B,1,H,W), ab_n (B,2,H,W)) in ~[-1, 1]."""
    L = lab[:, :1] / L_SCALE - L_SHIFT
    ab = lab[:, 1:] / AB_SCALE
    return L, ab


def denormalize_lab(L_n: torch.Tensor, ab_n: torch.Tensor) -> torch.Tensor:
    """Inverse of `normalize_lab`: returns Lab (B,3,H,W)."""
    return torch.cat([(L_n + L_SHIFT) * L_SCALE, ab_n * AB_SCALE], dim=1)


def lab_to_rgb_normalized(L_n: torch.Tensor, ab_n: torch.Tensor) -> torch.Tensor:
    """Convenience: normalised (L, ab) straight to RGB in [0,1]."""
    return lab_to_rgb(denormalize_lab(L_n, ab_n))
