"""Per-batch metrics used in the evaluation (proposal Sec. V).

All functions take RGB tensors in [0, 1], shape (B, 3, H, W), unless stated otherwise.
FID and LPIPS wrap standard libraries; the rest is implemented here.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.color import normalize_lab, rgb_to_lab
from src.losses.colorfulness import colorfulness
from src.prior.rarity import hard_bin_counts


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """(B,) PSNR in dB, peak = 1."""
    mse = ((pred - gt) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def ssim(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """(B,) SSIM (Gaussian window 11, sigma 1.5, data_range 1)."""
    from torchmetrics.functional.image import structural_similarity_index_measure as _ssim
    return _ssim(pred, gt, data_range=1.0, reduction="none")


def colorfulness_gap(pred: torch.Tensor, gt: torch.Tensor):
    """Returns (|C(pred) - C(gt)| per image, C(pred), C(gt)); Hasler-Susstrunk colourfulness."""
    cp, cg = colorfulness(pred), colorfulness(gt)
    return (cp - cg).abs(), cp, cg


def ab_hist_hard(rgb: torch.Tensor, K: int) -> torch.Tensor:
    """(B, K, K) normalised hard ab histogram of each image."""
    _, ab = normalize_lab(rgb_to_lab(rgb))
    return torch.stack([hard_bin_counts(a[None], K).float() / (a.shape[-1] * a.shape[-2])
                        for a in ab])


def hist_intersection(pred: torch.Tensor, gt: torch.Tensor, K: int = 32) -> torch.Tensor:
    """(B,) sum_k min(h_pred_k, h_gt_k) in [0, 1]; 1 = identical ab distributions."""
    return torch.minimum(ab_hist_hard(pred, K), ab_hist_hard(gt, K)).sum(dim=(1, 2))


def ab_bin_index(rgb: torch.Tensor, K: int) -> torch.Tensor:
    """Flat hard ab bin index (a_bin * K + b_bin) of every pixel, (B*H*W,) int64."""
    _, ab = normalize_lab(rgb_to_lab(rgb))
    idx = ((ab + 1) / 2 * K).floor().long().clamp(0, K - 1)
    return (idx[:, 0] * K + idx[:, 1]).flatten()


class RareBinRecall:
    """Recall of the rarest ab bins.

    Rare set R = the least frequent OBSERVED bins (training prior p > 0) that together hold at most
    `mass` (default 5%) of the training colour mass. Over the whole test set:

        recall = #{pixels with gt in R and pred in R} / #{pixels with gt in R}

    Also tracks the share of predicted pixels falling in R vs. the share of gt pixels (ratio ~1
    means the rare-colour frequency is reproduced; a desaturated model gives a ratio << 1).
    """

    def __init__(self, prior_path: str, mass: float = 0.05):
        pr = np.load(prior_path)
        p = torch.from_numpy(pr["p"]).double()
        self.K = p.shape[0]
        order = torch.argsort(p.flatten())
        order = order[p.flatten()[order] > 0]                 # observed bins only
        cum = torch.cumsum(p.flatten()[order], 0)
        n_rare = max(1, int((cum <= mass).sum().item()))   # total mass <= `mass`
        mask = torch.zeros(self.K * self.K, dtype=torch.bool)
        mask[order[:n_rare]] = True
        self.rare = mask                                       # flat (K*K,) bool
        self.hit = self.gt_rare = self.pred_rare = self.total = 0

    def _flat_idx(self, rgb):
        return ab_bin_index(rgb, self.K)

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        m = self.rare.to(pred.device)
        g, p = m[self._flat_idx(gt)], m[self._flat_idx(pred)]
        self.hit += (g & p).sum().item(); self.gt_rare += g.sum().item()
        self.pred_rare += p.sum().item(); self.total += g.numel()

    def compute(self) -> dict:
        return {"rare_bin_recall": self.hit / max(self.gt_rare, 1),
                "rare_mass_ratio": self.pred_rare / max(self.gt_rare, 1),
                "n_rare_bins": int(self.rare.sum())}
