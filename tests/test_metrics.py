import numpy as np
import torch

from eval.metrics import RareBinRecall, colorfulness_gap, hist_intersection, psnr, ssim


def test_identical_images_are_perfect():
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-4)
    assert psnr(x, x).min() > 90
    assert torch.allclose(hist_intersection(x, x, 16), torch.ones(2), atol=1e-5)
    assert colorfulness_gap(x, x)[0].max() < 1e-3


def test_hist_intersection_in_unit_range_and_drops_for_gray():
    x = torch.rand(2, 3, 64, 64)
    gray = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    hi = hist_intersection(gray, x, 16)
    assert ((hi >= 0) & (hi <= 1)).all() and hi.max() < 0.9


def test_rare_bin_recall(tmp_path):
    K = 4
    p = np.full((K, K), 0.0); p[2, 2] = 0.9; p[0, 0] = 0.06; p[3, 3] = 0.04   # rarest: (3,3)
    f = tmp_path / "prior.npz"; np.savez(f, p=p)
    r = RareBinRecall(str(f), mass=0.05)
    assert r.rare.sum() == 1 and r.rare[3 * K + 3]                         # only the rarest bin
    gt = torch.rand(1, 3, 32, 32)
    r.update(gt, gt)                                                        # perfect prediction
    out = r.compute()
    if r.gt_rare:
        assert out["rare_bin_recall"] == 1.0
