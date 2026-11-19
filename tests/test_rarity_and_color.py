import numpy as np
import torch

from src.config import Config, load_config
from src.data.color import (denormalize_lab, lab_to_rgb, normalize_lab, rgb_to_lab)
from src.prior.rarity import hard_bin_counts, rarity_weights, smooth_prior


# ---------------- prior / rarity weights ----------------

def test_hard_bin_counts_total_and_location():
    ab = torch.zeros(1, 2, 4, 4)             # a=b=0 -> centre bin boundary -> bin K/2
    c = hard_bin_counts(ab, K=8)
    assert c.sum().item() == 16 and c[4, 4].item() == 16


def test_smooth_prior_normalised():
    counts = torch.rand(32, 32, dtype=torch.float64)
    p = smooth_prior(counts, 0.75)
    assert abs(p.sum().item() - 1) < 1e-12 and (p >= 0).all()


def test_smoothing_gives_mass_to_neighbours():
    counts = torch.zeros(16, 16, dtype=torch.float64); counts[8, 8] = 100
    p = smooth_prior(counts, 1.0)
    assert p[8, 9] > 0 and p[8, 8] == p.max()


def test_rarity_weights_normalisation_and_monotone():
    K = 16
    p = smooth_prior(torch.rand(K, K, dtype=torch.float64) ** 4, 0.75)
    w = rarity_weights(p, gamma=0.5)
    assert abs((p * w).sum().item() - 1) < 1e-10          # sum_k p_k w_k = 1
    order = torch.argsort(p.flatten())
    ws = w.flatten()[order]
    assert (ws[1:] <= ws[:-1] + 1e-12).all()              # rarer bin -> larger weight
    assert (w > 0).all() and torch.isfinite(w).all()


def test_gamma_one_gives_uniform_weights():
    p = smooth_prior(torch.rand(8, 8, dtype=torch.float64), 0.75)
    w = rarity_weights(p, gamma=1.0)
    assert torch.allclose(w, torch.ones_like(w), atol=1e-10)


# ---------------- colour conversion ----------------

def test_rgb_lab_roundtrip():
    rgb = torch.rand(2, 3, 16, 16) * 0.98 + 0.01
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert torch.allclose(rgb, back, atol=1e-4)


def test_matches_skimage():
    from skimage.color import rgb2lab
    rgb = torch.rand(1, 3, 8, 8)
    ours = rgb_to_lab(rgb)[0].permute(1, 2, 0).numpy()
    ref = rgb2lab(rgb[0].permute(1, 2, 0).numpy())
    assert np.abs(ours - ref).max() < 0.05


def test_known_colours():
    white = rgb_to_lab(torch.ones(1, 3, 1, 1))[0, :, 0, 0]
    black = rgb_to_lab(torch.zeros(1, 3, 1, 1))[0, :, 0, 0]
    assert abs(white[0] - 100) < 0.05 and white[1:].abs().max() < 0.05
    assert abs(black[0]) < 0.05


def test_normalisation_roundtrip_and_range():
    rgb = torch.rand(2, 3, 8, 8)
    lab = rgb_to_lab(rgb)
    L_n, ab_n = normalize_lab(lab)
    assert L_n.min() >= -1 - 1e-4 and L_n.max() <= 1 + 1e-4
    assert ab_n.abs().max() <= 1.0                       # sRGB gamut fits in +-110
    assert torch.allclose(denormalize_lab(L_n, ab_n), lab, atol=1e-4)


def test_color_conversion_gradients_finite():
    rgb = (torch.rand(1, 3, 8, 8) * 0.9 + 0.05).requires_grad_(True)
    rgb_to_lab(rgb).sum().backward()
    assert torch.isfinite(rgb.grad).all()
    # including pure black / white where the Lab curve has a kink
    edge = torch.tensor([0.0, 1.0]).view(1, 1, 1, 2).repeat(1, 3, 1, 1).requires_grad_(True)
    rgb_to_lab(edge).sum().backward()
    assert torch.isfinite(edge.grad).all()


# ---------------- config ----------------

def test_config_cli_overrides_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: foo\ngrid: 8\nrarity: false\n")
    cfg = load_config(["--config", str(p), "--K", "16", "--lambda_h", "2.5"])
    assert (cfg.name, cfg.grid, cfg.rarity, cfg.K, cfg.lambda_h) == ("foo", 8, False, 16, 2.5)
    assert load_config([]) == Config()


def test_config_bool_flag_and_unknown_key(tmp_path):
    import pytest
    assert load_config(["--rarity", "off", "--multiscale", "false"]).rarity is False
    p = tmp_path / "bad.yaml"; p.write_text("not_a_field: 1\n")
    with pytest.raises(ValueError):
        load_config(["--config", str(p)])
