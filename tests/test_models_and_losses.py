"""Shapes of the networks, colourfulness loss, and generator-side loss wiring."""
import torch

from src.config import Config
from src.data.color import normalize_lab, rgb_to_lab
from src.losses.colorfulness import colorfulness, colorfulness_loss
from src.losses.hist_loss import RarityHistLoss
from src.models import build_models
from src.train import discriminator_loss, generator_loss


def test_generator_and_patchgan_shapes():
    G, D = build_models()
    L = torch.randn(2, 1, 256, 256)
    ab = G(L)
    assert ab.shape == (2, 2, 256, 256) and ab.abs().max() <= 1.0          # tanh range
    assert D(L, ab).shape == (2, 1, 30, 30)                                  # 70x70 PatchGAN


def test_colorfulness_gray_is_zero_and_colour_is_larger():
    gray = torch.full((1, 3, 32, 32), 0.5)
    vivid = torch.rand(1, 3, 32, 32)
    assert colorfulness(gray).item() < 1e-2
    assert colorfulness(vivid).item() > 20


def test_colorfulness_loss_gradient_finite_on_gray():
    x = torch.full((1, 3, 16, 16), 0.5, requires_grad=True)       # degenerate: zero variance
    colorfulness_loss(x).backward()
    assert torch.isfinite(x.grad).all()


def test_generator_loss_terms_and_gradients():
    cfg = Config(lambda_h=1.0, lambda_colorful=0.5)
    G, D = build_models()
    hist = RarityHistLoss(K=8, grid=2)
    rgb = torch.rand(2, 3, 256, 256)
    L, ab = normalize_lab(rgb_to_lab(rgb))
    fake = G(L)
    total, terms = generator_loss(cfg, D, hist, L, ab, fake)
    assert set(terms) == {"gan", "l1", "hist", "col"}
    total.backward()
    g = [p.grad for p in G.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g)
    assert torch.isfinite(discriminator_loss(D, L, ab, fake))


def test_vanilla_has_only_gan_and_l1():
    G, D = build_models()
    L = torch.randn(1, 1, 256, 256)
    _, terms = generator_loss(Config(), D, None, L, torch.zeros(1, 2, 256, 256), G(L))
    assert set(terms) == {"gan", "l1"}
