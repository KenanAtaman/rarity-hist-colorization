import torch

from src.losses.soft_hist import bin_centers, soft_histograms, soft_histogram_global


def rand_ab(B=2, H=32, W=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, 2, H, W, generator=g) * 2 - 1


def test_shapes():
    ab = rand_ab()
    assert soft_histograms(ab, K=16, grid=1).shape == (2, 1, 16, 16)
    assert soft_histograms(ab, K=16, grid=4).shape == (2, 16, 16, 16)
    assert soft_histogram_global(ab, K=16).shape == (2, 16, 16)


def test_normalisation_global_and_patches():
    ab = rand_ab()
    for grid in (1, 2, 4):
        h = soft_histograms(ab, K=32, grid=grid)
        sums = h.sum(dim=(-2, -1))
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
        assert (h >= 0).all()


def test_normalisation_at_range_edges():
    # pixels at +-1 (and beyond) must still contribute exactly mass 1
    ab = torch.tensor([-1.0, 1.0, 1.2, -1.2]).view(1, 1, 2, 2).repeat(1, 2, 1, 1)
    h = soft_histograms(ab, K=8, grid=1)
    assert torch.allclose(h.sum(), torch.tensor(1.0), atol=1e-6)


def test_global_equals_mean_of_patches():
    ab = rand_ab(H=32, W=32)
    patches = soft_histograms(ab, K=16, grid=4)
    glob = soft_histograms(ab, K=16, grid=1)[:, 0]
    assert torch.allclose(patches.mean(1), glob, atol=1e-6)


def test_matches_slow_reference_loop():
    """Vectorised patches must equal a naive per-patch, per-pixel implementation."""
    K, sigma, grid = 8, 0.75, 2
    ab = rand_ab(B=1, H=8, W=8)
    fast = soft_histograms(ab, K, sigma, grid)[0]
    c = bin_centers(K)
    s = sigma * 2.0 / K
    hp = 8 // grid
    for gi in range(grid):
        for gj in range(grid):
            h = torch.zeros(K, K)
            for i in range(gi * hp, (gi + 1) * hp):
                for j in range(gj * hp, (gj + 1) * hp):
                    ka = torch.softmax(-(ab[0, 0, i, j] - c) ** 2 / (2 * s * s), 0)
                    kb = torch.softmax(-(ab[0, 1, i, j] - c) ** 2 / (2 * s * s), 0)
                    h += torch.outer(ka, kb)
            h /= hp * hp
            assert torch.allclose(fast[gi * grid + gj], h, atol=1e-6)


def test_peak_is_in_correct_bin():
    K = 8
    c = bin_centers(K)
    ab = torch.zeros(1, 2, 4, 4)
    ab[:, 0], ab[:, 1] = c[2], c[5]
    h = soft_histogram_global(ab, K, sigma=0.2)[0]
    assert h.argmax().item() == 2 * K + 5


def test_gradients_finite_nonzero():
    ab = rand_ab().requires_grad_(True)
    soft_histograms(ab, K=16, grid=4)[:, :, 3, 4].sum().backward()
    assert torch.isfinite(ab.grad).all()
    assert ab.grad.abs().sum() > 0


def test_indivisible_grid_raises():
    import pytest
    with pytest.raises(AssertionError):
        soft_histograms(rand_ab(H=30, W=30), grid=4)
