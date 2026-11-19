import torch

from src.losses.hellinger import weighted_sq_hellinger
from src.losses.hist_loss import RarityHistLoss
from src.losses.soft_hist import soft_histograms


def rand_ab(B=2, H=32, W=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, 2, H, W, generator=g) * 2 - 1


def rand_w(K, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(K, K, generator=g) + 0.1


# ---------------- Hellinger ----------------

def test_hellinger_zero_for_identical_and_symmetric():
    h = torch.softmax(torch.randn(3, 8 * 8), -1).view(3, 8, 8)
    g = torch.softmax(torch.randn(3, 8 * 8), -1).view(3, 8, 8)
    w = rand_w(8)
    assert torch.allclose(weighted_sq_hellinger(h, h, w), torch.zeros(3), atol=1e-7)
    assert torch.allclose(weighted_sq_hellinger(h, g, w), weighted_sq_hellinger(g, h, w))
    assert (weighted_sq_hellinger(h, g, w) > 0).all()


def test_hellinger_unit_weights_matches_textbook_bounds():
    # disjoint supports, w=1: 0.5 * (1 + 1) = 1 (max Hellinger^2), up to eps
    h = torch.zeros(1, 4, 4); h[0, 0, 0] = 1
    g = torch.zeros(1, 4, 4); g[0, 3, 3] = 1
    d = weighted_sq_hellinger(h, g, None)
    assert torch.allclose(d, torch.ones(1), atol=1e-3)


def test_hellinger_gradient_finite_on_empty_bins():
    """The eps inside sqrt must stop NaN/inf gradients when bins are empty."""
    h = torch.zeros(1, 4, 4); h[0, 0, 0] = 1            # almost all bins empty
    h_hat = torch.zeros(1, 4, 4, requires_grad=True)    # prediction entirely empty
    weighted_sq_hellinger(h, h_hat, None, eps=1e-8).sum().backward()
    assert torch.isfinite(h_hat.grad).all()


# ---------------- full loss ----------------

def test_loss_zero_when_prediction_equals_target():
    ab = rand_ab()
    for ms in (True, False):
        loss = RarityHistLoss(K=16, grid=4, multiscale=ms, w=rand_w(16))(ab, ab)
        assert loss.abs().item() < 1e-6


def test_loss_scalar_finite_positive():
    loss = RarityHistLoss(K=16, grid=4, w=rand_w(16))(rand_ab(seed=1), rand_ab(seed=2))
    assert loss.ndim == 0 and torch.isfinite(loss) and loss > 0


def test_gradients_nonzero_finite_random_prediction():
    pred = rand_ab(seed=1).requires_grad_(True)
    RarityHistLoss(K=16, grid=4, w=rand_w(16))(pred, rand_ab(seed=2)).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_gradients_finite_when_most_bins_empty():
    """Constant-colour prediction (the desaturated failure mode): nearly all bins empty."""
    pred = torch.zeros(2, 2, 32, 32, requires_grad=True)
    for ms in (True, False):
        pred.grad = None
        RarityHistLoss(K=32, grid=4, multiscale=ms, w=rand_w(32))(pred, rand_ab()).backward()
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum() > 0


def test_pushing_prediction_toward_target_reduces_loss():
    gt = rand_ab(seed=2)
    pred = torch.zeros_like(gt, requires_grad=True)
    crit = RarityHistLoss(K=16, grid=2, w=rand_w(16))
    first = crit(pred, gt).item()
    opt = torch.optim.SGD([pred], lr=50.0)
    for _ in range(30):
        opt.zero_grad(); crit(pred, gt).backward(); opt.step()
    assert crit(pred, gt).item() < first


def test_multiscale_matches_manual_formula():
    K, g, beta = 8, 2, 0.7
    w = rand_w(K)
    pred, gt = rand_ab(B=1, seed=1), rand_ab(B=1, seed=2)
    hp = soft_histograms(pred, K, 0.75, g)[0]
    hg = soft_histograms(gt, K, 0.75, g)[0]
    glob = weighted_sq_hellinger(hg.mean(0), hp.mean(0), w)
    loc = weighted_sq_hellinger(hg, hp, w).mean()
    expected = glob + beta * loc
    got = RarityHistLoss(K=K, grid=g, beta=beta, w=w)(pred, gt)
    assert torch.allclose(got, expected, atol=1e-6)


def test_multiscale_off_equals_global_only():
    K = 8
    pred, gt = rand_ab(B=1, seed=1), rand_ab(B=1, seed=2)
    loss = RarityHistLoss(K=K, grid=4, multiscale=False)(pred, gt)
    h1 = soft_histograms(gt, K, 0.75, 1)[0, 0]
    h2 = soft_histograms(pred, K, 0.75, 1)[0, 0]
    assert torch.allclose(loss, weighted_sq_hellinger(h1, h2, None), atol=1e-6)


def test_rarity_weights_change_the_loss():
    pred, gt = rand_ab(seed=1), rand_ab(seed=2)
    a = RarityHistLoss(K=16, grid=2, w=None)(pred, gt)
    b = RarityHistLoss(K=16, grid=2, w=rand_w(16) * 10)(pred, gt)
    assert not torch.allclose(a, b)


def test_w_moves_with_module_and_is_not_a_parameter():
    crit = RarityHistLoss(K=8, w=rand_w(8))
    assert len(list(crit.parameters())) == 0
    assert "w" in dict(crit.named_buffers())


def test_batch_vectorisation_matches_per_sample():
    K = 8
    w = rand_w(K)
    pred, gt = rand_ab(B=3, seed=1), rand_ab(B=3, seed=2)
    crit = RarityHistLoss(K=K, grid=2, w=w)
    batch = crit(pred, gt)
    per = torch.stack([crit(pred[i:i + 1], gt[i:i + 1]) for i in range(3)]).mean()
    assert torch.allclose(batch, per, atol=1e-6)
