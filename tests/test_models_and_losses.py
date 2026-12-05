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


def test_zhang_annealed_mean_decoding():
    """Baseline (4): T = 1 is the plain expectation over the 313 bins; a small T moves the
    output to the most likely bin's colour (annealed mean of Zhang et al., T = 0.38 in the paper).
    No pretrained weights needed: the logits are replaced by fixed values with a hook."""
    from src.baselines.zhang import ZhangECCV16

    torch.manual_seed(0)
    logits = torch.randn(1, 313, 4, 4)
    logits[:, 7] += 10.0                                       # bin 7 is the most likely everywhere
    centers = torch.randn(2, 313)                              # stand-in for the 313 ab bin centres
    out = {}
    for T in (1.0, 0.38, 1e-3):
        net = ZhangECCV16(T=T).eval()
        net.model_out.weight.data = centers[:, :, None, None].clone()
        net.model8.register_forward_hook(lambda m, i, o: logits)
        with torch.no_grad():
            out[T] = net(torch.zeros(1, 1, 16, 16))
    mean = (torch.softmax(logits, 1)[0, :, 0, 0, None] * centers.T).sum(0)
    assert torch.allclose(out[1.0][0, :, 0, 0], mean, atol=1e-5)
    assert torch.allclose(out[1e-3][0, :, 0, 0], centers[:, 7], atol=1e-4)
    # the annealed mean lies between the plain mean and the mode
    d = lambda a: (a[0, :, 0, 0] - centers[:, 7]).norm()
    assert d(out[1e-3]) < d(out[0.38]) < d(out[1.0])
