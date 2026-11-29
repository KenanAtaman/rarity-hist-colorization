"""Compute the empirical ab prior p, its smoothed version p_tilde and rarity weights w_k.

Run ONCE, on the TRAINING split only (never val/test):

    python -m src.prior.compute_prior --config configs/ours_full.yaml

Reads cfg.train_list, writes cfg.prior_path (npz with p, p_tilde, w_k, K, gamma, sigma).
For K / gamma ablations pass --K / --gamma / --prior_path to get a separate file.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import load_config
from ..data.color import normalize_lab, rgb_to_lab
from ..data.dataset import ImageListDataset
from .rarity import hard_bin_counts, rarity_weights, smooth_prior


def compute_prior(cfg, size: int = 128, device: str = "cpu"):
    # Images are down-sized to `size` px for speed: the colour statistics barely change.
    ds = ImageListDataset(cfg.data_root, cfg.train_list, size=size, train=False)
    dl = DataLoader(ds, batch_size=64, num_workers=cfg.num_workers)
    counts = torch.zeros(cfg.K, cfg.K, dtype=torch.float64, device=device)
    for i, rgb in enumerate(dl):
        _, ab = normalize_lab(rgb_to_lab(rgb.to(device)))
        counts += hard_bin_counts(ab, cfg.K)
        if i % 50 == 0:
            print(f"  batch {i}/{len(dl)}", flush=True)
    p = counts / counts.sum()
    p_tilde = smooth_prior(p, cfg.prior_sigma)
    w = rarity_weights(p_tilde, cfg.gamma)
    return p, p_tilde, w


if __name__ == "__main__":
    cfg = load_config()
    assert "train" in cfg.train_list, "the prior must be computed on the TRAINING split only"
    p, p_tilde, w = compute_prior(cfg)
    # gamma = 0 gives w = 1/p_tilde, which is infinite on bins the train set never fills.
    if not torch.isfinite(w).all():
        raise SystemExit(f"non-finite rarity weights for gamma={cfg.gamma}: use gamma > 0")
    np.savez(cfg.prior_path, p=p.numpy(), p_tilde=p_tilde.numpy(), w_k=w.numpy(),
             K=cfg.K, gamma=cfg.gamma, sigma=cfg.prior_sigma)
    print(f"saved {cfg.prior_path}: w_k range [{w.min():.3g}, {w.max():.3g}]")
