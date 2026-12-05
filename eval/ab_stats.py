"""Dataset-level ab statistics of trained models on the COCO test set (analysis for the report).

    python -m eval.ab_stats --results_dir results vanilla_e40_s0 ours_e40_s0 l1only_e40_s0 zhang

For every run (folder results/<run>/ with config.yaml and last.pt; "zhang" / "zhang_annealed" =
the pretrained Zhang et al. model with mean / annealed-mean decoding) this writes results/<run>/ab_stats.npz, and skips runs that already have it:

    conf     (K*K, K*K) int64   pixel counts, row = ground-truth ab bin, column = predicted ab bin
    cf_pred  (N,) float32       per-image colourfulness of the prediction
    cf_gt    (N,) float32       per-image colourfulness of the ground truth
    hi       (N,) float32       per-image histogram intersection (K = 32 hard bins)

The bins are the fixed evaluation bins of eval/evaluate.py (EVAL_K = 32 hard bins on ab in
[-1, 1]), so every run is counted on the same grid. `conf` contains everything needed for
rarity-stratified analyses (marginals, recall per rarity group, ...) without re-running the
model; the per-image arrays allow paired tests between two models over the same images.
The helpers at the bottom (rarity_groups, group_stats) are used by the report's figure script.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from eval.evaluate import EVAL_K, ZHANG_MODELS, load_generator
from eval.metrics import colorfulness_gap, hist_intersection
from eval.metrics.image_metrics import ab_bin_index
from src.config import load_config
from src.data.color import lab_to_rgb_normalized
from src.data.dataset import make_loader
from src.train import pick_device, to_Lab_norm


def batch_stats(pred: torch.Tensor, gt: torch.Tensor, K: int = EVAL_K):
    """Statistics of one batch of RGB images in [0, 1].

    Returns (conf, cf_pred, cf_gt, hi): conf is the flat (K*K*K*K,) joint count of
    (ground-truth bin, predicted bin) over all pixels; the others are (B,) per-image values.
    """
    g, p = ab_bin_index(gt, K), ab_bin_index(pred, K)
    conf = torch.bincount(g * (K * K) + p, minlength=(K * K) ** 2)
    _, cp, cg = colorfulness_gap(pred, gt)
    return conf, cp, cg, hist_intersection(pred, gt, K)


@torch.no_grad()
def run_stats(cfg, G, device, test_list: str, K: int = EVAL_K, batch_size: int = 32) -> dict:
    loader = make_loader(cfg, test_list, train=False, batch_size=batch_size)
    conf = torch.zeros((K * K) ** 2, dtype=torch.int64, device=device)
    cp_all, cg_all, hi_all = [], [], []
    for rgb in loader:
        rgb = rgb.to(device)
        L, ab = to_Lab_norm(rgb)
        gt = lab_to_rgb_normalized(L, ab)          # same pipeline as eval/evaluate.py
        pred = lab_to_rgb_normalized(L, G(L))
        c, cp, cg, hi = batch_stats(pred, gt, K)
        conf += c
        cp_all.append(cp.cpu()); cg_all.append(cg.cpu()); hi_all.append(hi.cpu())
    return {"conf": conf.view(K * K, K * K).cpu().numpy(),
            "cf_pred": torch.cat(cp_all).numpy().astype(np.float32),
            "cf_gt": torch.cat(cg_all).numpy().astype(np.float32),
            "hi": torch.cat(hi_all).numpy().astype(np.float32)}


# ---------------------------------------------------------------------------------------------
# Analysis helpers (CPU, numpy): used by "final report/make_figures.py".
# ---------------------------------------------------------------------------------------------

def rarity_groups(p: np.ndarray, edges=(0.05, 0.20, 0.50, 1.0)) -> np.ndarray:
    """Assign every observed bin of the training prior p (K, K) to a rarity group.

    Bins are sorted from rarest to most common; group g holds the bins whose cumulative training
    mass lies in (edges[g-1], edges[g]] (the last group takes the rest). Group 0 with
    edges[0] = 0.05 is the rare set of the rare-bin recall metric (eval.metrics.RareBinRecall). Bins never seen in training get -1. Returns a flat (K*K,) int array.
    """
    flat = p.flatten().astype(np.float64)
    order = np.argsort(flat, kind="stable")
    order = order[flat[order] > 0]
    cum = np.cumsum(flat[order])
    grp = np.full(flat.shape, -1, dtype=np.int64)
    grp[order] = np.searchsorted(np.asarray(edges), cum, side="left").clip(max=len(edges) - 1)
    return grp


def group_stats(conf: np.ndarray, groups: np.ndarray) -> dict:
    """Per rarity group: GT pixel share, predicted pixel share and recall (GT and prediction both
    in the group). Group 0 reproduces rare_bin_recall / rare_mass_ratio of eval/evaluate.py."""
    n_groups = int(groups.max()) + 1
    total = conf.sum()
    out = {"gt_share": [], "pred_share": [], "recall": []}
    for g in range(n_groups):
        m = groups == g
        gt_n = conf[m].sum()
        out["gt_share"].append(gt_n / total)
        out["pred_share"].append(conf[:, m].sum() / total)
        out["recall"].append(conf[np.ix_(m, m)].sum() / max(gt_n, 1))
    return {k: np.asarray(v) for k, v in out.items()}


def main(argv=None) -> list:
    """Compute ab_stats.npz for every run; returns the runs that failed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folder names under --results_dir; 'zhang' / 'zhang_annealed' = pretrained baseline")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--test_list", default=None, help="default: the run's own test_list (COCO test split)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute even if ab_stats.npz exists")
    args = ap.parse_args(argv)

    done, failed = [], []
    for run in args.runs:
        out = os.path.join(args.results_dir, run, "ab_stats.npz")
        if os.path.exists(out) and not args.force:
            print(f"skip {run}: {out} exists"); continue
        try:
            if run in ZHANG_MODELS:
                cfg = load_config(["--name", run, "--results_dir", args.results_dir])
            else:
                cfg = load_config(["--config", os.path.join(args.results_dir, run, "config.yaml"),
                                   "--results_dir", args.results_dir])
            cfg.num_workers = args.num_workers
            device = pick_device(cfg.device)
            G = load_generator(cfg, "last", run if run in ZHANG_MODELS else "ours", device)
            res = run_stats(cfg, G, device, args.test_list or cfg.test_list)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".tmp.npz"
            np.savez_compressed(tmp, **res)
            os.replace(tmp, out)
            print(f"saved {out}  ({len(res['hi'])} images)"); done.append(run)
        except Exception as e:                     # one broken run must not stop the others
            print(f"!! {run} failed: {type(e).__name__}: {e}"); failed.append(run)
    print(f"ab_stats finished: {len(done)} computed, {len(failed)} failed {failed if failed else ''}")
    return failed


if __name__ == "__main__":
    main()
