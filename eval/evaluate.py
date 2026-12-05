"""Evaluate a trained model (or the pretrained Zhang baseline) on a test list.

    python -m eval.evaluate --config configs/ours_full.yaml                 # uses results/<name>/last.pt
    python -m eval.evaluate --config configs/ours_full.yaml --ckpt best
    python -m eval.evaluate --name zhang --model zhang                      # baseline (4), released decoding
    python -m eval.evaluate --name zhang_annealed --model zhang_annealed    # baseline (4), annealed mean T=0.38
    python -m eval.evaluate --config configs/ours_full.yaml --test_list artifacts/splits/places_test.txt --tag places

Writes results/<name>/metrics[_tag].json with FID, LPIPS, PSNR, SSIM, histogram intersection,
colourfulness gap, rare-bin recall. Every model is evaluated at the same resolution (256x256
centre crop) on the same images, from the same grayscale input L.

The metric settings are fixed for ALL runs, independent of the run's own K / gamma / prior:
histogram intersection uses EVAL_K = 32 bins and the rare-bin set comes from EVAL_PRIOR (the
default K=32 train prior). Otherwise the K16 / K64 ablations would be scored on different bins
and their numbers could not be compared with the other rows of the table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from eval.metrics import RareBinRecall, colorfulness_gap, hist_intersection, psnr, ssim
from src.config import load_config
from src.data.color import lab_to_rgb_normalized
from src.data.dataset import make_loader
from src.models import UNetGenerator
from src.train import pick_device, to_Lab_norm

EVAL_K = 32
EVAL_PRIOR = "artifacts/prior_K32_g0.5.npz"


ZHANG_MODELS = ("zhang", "zhang_annealed")          # pretrained baseline (4): mean / annealed-mean decoding


def load_generator(cfg, ckpt: str, model: str, device):
    if model in ZHANG_MODELS:
        from src.baselines.zhang import ANNEALED_T, load_zhang
        return load_zhang(device, T=ANNEALED_T if model == "zhang_annealed" else 1.0)
    G = UNetGenerator().to(device)
    path = os.path.join(cfg.results_dir, cfg.name, f"{ckpt}.pt")
    G.load_state_dict(torch.load(path, map_location=device)["G"])
    return G.eval()


@torch.no_grad()
def evaluate(cfg, G, device, test_list: str, max_images: int = 0, batch_size: int = 32,
             eval_prior: str = EVAL_PRIOR, eval_K: int = EVAL_K) -> dict:
    import lpips
    from torchmetrics.image.fid import FrechetInceptionDistance

    loader = make_loader(cfg, test_list, train=False, batch_size=batch_size)
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    rare = RareBinRecall(eval_prior)                  # same rare set for every run
    sums, n = {}, 0

    def acc(name, v):
        sums[name] = sums.get(name, 0.0) + v.sum().item()

    for rgb in loader:
        rgb = rgb.to(device)
        L, ab = to_Lab_norm(rgb)
        gt = lab_to_rgb_normalized(L, ab)          # gamut-clipped GT: same pipeline as the prediction
        pred = lab_to_rgb_normalized(L, G(L))
        acc("psnr", psnr(pred, gt)); acc("ssim", ssim(pred, gt))
        acc("lpips", lp(pred * 2 - 1, gt * 2 - 1).flatten())
        acc("hist_intersection", hist_intersection(pred, gt, eval_K))
        gap, cp, cg = colorfulness_gap(pred, gt)
        acc("colorfulness_gap", gap); acc("colorfulness_pred", cp); acc("colorfulness_gt", cg)
        rare.update(pred, gt)
        fid.update(gt, real=True); fid.update(pred, real=False)
        n += rgb.shape[0]
        if max_images and n >= max_images:
            break
    res = {k: v / n for k, v in sums.items()}
    res["fid"] = fid.compute().item()
    res.update(rare.compute())
    res["n_images"] = n
    return res


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--ckpt", default="last", choices=["last", "best"])
    pre.add_argument("--model", default="ours", choices=["ours", *ZHANG_MODELS])
    pre.add_argument("--tag", default="")
    pre.add_argument("--max_images", type=int, default=0)
    known, rest = pre.parse_known_args()
    cfg = load_config(rest)
    device = pick_device(cfg.device)
    G = load_generator(cfg, known.ckpt, known.model, device)
    res = evaluate(cfg, G, device, cfg.test_list, known.max_images)
    out = os.path.join(cfg.results_dir, cfg.name)
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"metrics{'_' + known.tag if known.tag else ''}.json")
    with open(fn, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2)); print("saved", fn)
