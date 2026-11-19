"""Differentiable soft 2D `ab` histograms (global + local patches), fully vectorised.

Idea
----
A hard histogram (count pixels per bin) has zero gradient almost everywhere. Instead
each pixel spreads its unit mass over nearby bins with a Gaussian kernel, so the
histogram is a smooth function of the predicted `ab`.

Because the Gaussian is separable, the K x K kernel is a product of two 1D kernels:

    A_a[n, i] = softmax_i( -(a_n - c_i)^2 / (2 sigma^2) )     # (N, K)
    A_b[n, j] = softmax_j( -(b_n - c_j)^2 / (2 sigma^2) )     # (N, K)
    h[i, j]   = (1/N) * sum_n A_a[n, i] * A_b[n, j]  =  (A_a^T A_b)[i, j] / N

The 1D kernels are normalised per pixel (each row sums to 1), so every pixel
contributes exactly mass 1 and the histogram sums to exactly 1, even for pixels
near the edge of the range. This replaces the "normalise at the end" step of the
proposal and gives the same normalisation property.

Patches
-------
For a g x g grid we cut the image into g*g equal patches and compute one histogram
per patch with a single batched matrix multiply (no Python loops over pixels or
patches). The global histogram is the mean of the patch histograms, which is
exactly the histogram of the whole image because patches have equal size.
"""
from __future__ import annotations

import torch


def bin_centers(K: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Centres of K equal bins covering the normalised ab range [-1, 1]."""
    width = 2.0 / K
    return -1.0 + width * (torch.arange(K, device=device, dtype=dtype) + 0.5)


def soft_assign(x: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    """1D soft assignment. x: (...,) -> (..., K), rows sum to 1.

    `sigma` is in NORMALISED ab units (the caller converts from bin widths).
    """
    d2 = (x.unsqueeze(-1) - centers) ** 2
    return torch.softmax(-d2 / (2.0 * sigma ** 2), dim=-1)


def soft_histograms(ab: torch.Tensor, K: int = 32, sigma: float = 0.75,
                    grid: int = 1) -> torch.Tensor:
    """Soft ab histograms for every patch of a grid x grid partition.

    Args:
        ab:    (B, 2, H, W) normalised ab in ~[-1, 1].
        K:     histogram resolution (K x K bins).
        sigma: kernel std in units of BIN WIDTHS (bin width = 2/K).
        grid:  g; the image is cut into g x g equal patches (g=1 -> whole image).

    Returns:
        (B, g*g, K, K) tensor; each K x K slice sums to 1. Patch order is
        row-major over the grid.
    """
    B, C, H, W = ab.shape
    assert C == 2, "ab must have 2 channels"
    assert H % grid == 0 and W % grid == 0, f"{H}x{W} not divisible by grid {grid}"
    hp, wp = H // grid, W // grid

    centers = bin_centers(K, ab.device, ab.dtype)
    sigma_ab = sigma * (2.0 / K)

    # (B, H, W, K) soft assignments for each channel
    A_a = soft_assign(ab[:, 0], centers, sigma_ab)
    A_b = soft_assign(ab[:, 1], centers, sigma_ab)

    def to_patches(A: torch.Tensor) -> torch.Tensor:
        # (B,H,W,K) -> (B*g*g, hp*wp, K)
        A = A.reshape(B, grid, hp, grid, wp, K)
        A = A.permute(0, 1, 3, 2, 4, 5)                  # (B, g, g, hp, wp, K)
        return A.reshape(B * grid * grid, hp * wp, K)

    Pa, Pb = to_patches(A_a), to_patches(A_b)
    h = torch.bmm(Pa.transpose(1, 2), Pb) / (hp * wp)    # (B*g*g, K, K)
    return h.reshape(B, grid * grid, K, K)


def soft_histogram_global(ab: torch.Tensor, K: int = 32, sigma: float = 0.75) -> torch.Tensor:
    """Whole-image soft histogram, (B, K, K)."""
    return soft_histograms(ab, K, sigma, grid=1)[:, 0]
