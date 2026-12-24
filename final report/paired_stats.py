"""Paired significance tests and rarity-stratified statistics for the final report.

Run from the repository root with the project venv:

    .venv/bin/python "final report/paired_stats.py"

Two kinds of paired test are reported for every comparison "A vs B" (A, B trained with the same
seeds 0..n-1 and evaluated on the same COCO-5k test images):

  * seed level  : one value per seed (from results/drive/table.csv and table_places.csv), paired
                  by seed, two-sided one-sample t-test on the differences A - B. This measures
                  whether the difference survives the randomness of TRAINING (n = 3 seeds).
  * image level : per-image colourfulness gap |C(pred) - C(gt)| and histogram intersection from
                  results/drive/<run>/ab_stats.npz, averaged over the seeds of each method, then a
                  two-sided Wilcoxon signed-rank test on the 5000 per-image differences. This
                  measures whether the difference is consistent over the TEST IMAGES (and is not
                  driven by a few images); it does not replace the seed-level test.

The rarity-stratified table splits the observed ab bins of the training prior into groups by
cumulative training mass (rarest 5 %, 5-20 %, 20-50 %, 50-100 %, eval.ab_stats.rarity_groups) and
reports, per group, predicted pixel share / ground-truth pixel share and recall.

Outputs (printed and written to final report/stats/):
    paired_seed.csv, paired_image.csv, stratified.csv, gap_decomposition.csv
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.ab_stats import group_stats, rarity_groups          # noqa: E402

RES = os.path.join(ROOT, "results", "drive")
OUT = os.path.join(ROOT, "final report", "stats")
PRIOR = os.path.join(ROOT, "artifacts", "prior_K32_g0.5.npz")
SEEDS = (0, 1, 2)
GROUP_NAMES = ["rarest 5%", "5-20%", "20-50%", "50-100%"]

# (A, B): run-name prefixes; the run of seed s is f"{prefix}_s{s}".
COMPARISONS = [
    ("ours_e40", "vanilla_e40"),
    ("ours_e40", "hist_rarityoff_e40"),
    ("hist_rarityoff_e40", "vanilla_e40"),
    ("ours_e40", "hist_global_unweighted_e40"),
    ("ours_e40", "ddcolor_colorfulness_e40"),
    ("l1only_hist_e40", "l1only_e40"),
    ("l1only_hist_e40", "l1only_hist_rarityoff_e40"),
    ("l1only_hist_rarityoff_e40", "l1only_e40"),
]
SEED_METRICS = ["fid", "lpips", "psnr", "ssim", "hist_intersection", "colorfulness_gap",
                "colorfulness_pred", "rare_bin_recall", "rare_mass_ratio"]
PLACES_METRICS = ["fid", "colorfulness_gap", "hist_intersection"]

# Methods of the stratified table: label -> run-name prefix (seeds 0-2) or a single run.
STRATIFIED = [("Pix2Pix", "vanilla_e40"), ("Unweighted hist.", "hist_global_unweighted_e40"),
              ("Colorfulness", "ddcolor_colorfulness_e40"), ("Rarity off", "hist_rarityoff_e40"),
              ("Ours", "ours_e40"), ("L1-only", "l1only_e40"),
              ("L1-only + L_hist, rarity off", "l1only_hist_rarityoff_e40"),
              ("L1-only + L_hist", "l1only_hist_e40"), ("Zhang et al.", "zhang_annealed")]


def read_table(name: str) -> dict:
    with open(os.path.join(RES, name)) as f:
        return {r["run"]: {k: float(v) for k, v in r.items() if k != "run" and v != ""}
                for r in csv.DictReader(f)}


def runs_of(prefix: str) -> list:
    """Seed runs of a method, or the single run itself (e.g. zhang_annealed)."""
    seeded = [f"{prefix}_s{s}" for s in SEEDS if os.path.isdir(os.path.join(RES, f"{prefix}_s{s}"))]
    return seeded or [prefix]


def load_ab(run: str):
    return np.load(os.path.join(RES, run, "ab_stats.npz"))


def seed_level(T: dict, a: str, b: str, metric: str) -> dict:
    d = np.array([T[f"{a}_s{s}"][metric] - T[f"{b}_s{s}"][metric] for s in SEEDS])
    p = stats.ttest_1samp(d, 0.0).pvalue
    return {"diff_mean": d.mean(), "diffs": " ".join(f"{x:+.4g}" for x in d), "p_t": p,
            "same_sign": bool(np.all(d > 0) or np.all(d < 0))}


def image_level(a: str, b: str) -> list:
    """Per-image Wilcoxon on seed-averaged colourfulness gap and histogram intersection."""
    rows = []
    A = [load_ab(f"{a}_s{s}") for s in SEEDS]
    B = [load_ab(f"{b}_s{s}") for s in SEEDS]
    per_image = {
        "colorfulness_gap": lambda d: np.abs(d["cf_pred"].astype(np.float64) - d["cf_gt"]),
        "hist_intersection": lambda d: d["hi"].astype(np.float64),
    }
    for metric, f in per_image.items():
        xa = np.mean([f(d) for d in A], axis=0)
        xb = np.mean([f(d) for d in B], axis=0)
        diff = xa - xb
        better = (diff < 0) if metric == "colorfulness_gap" else (diff > 0)
        # Per-seed Wilcoxon as well: is every single seed significant on its own?
        p_seeds = [stats.wilcoxon(f(da) - f(db)).pvalue for da, db in zip(A, B)]
        rows.append({"A": a, "B": b, "metric": metric, "n_images": len(diff),
                     "diff_mean": diff.mean(), "diff_median": np.median(diff),
                     "frac_A_better": better.mean(), "p_wilcoxon": stats.wilcoxon(diff).pvalue,
                     "p_wilcoxon_max_over_seeds": max(p_seeds)})
    return rows


def gap_decomposition(a: str, b: str) -> list:
    """Where does a difference in colourfulness gap (CG) come from? One row per seed, A - B.

    cg         : mean |C(pred) - C(gt)|
    cg_matched : the same after shifting and scaling C(pred) to the mean and spread of C(gt), so
                 only errors in WHICH images are colourful remain
    sd_pred    : spread of C(pred) over the test images
    """
    def stat(run):
        d = load_ab(run)
        p, t = d["cf_pred"].astype(np.float64), d["cf_gt"].astype(np.float64)
        matched = (p - p.mean()) / p.std() * t.std() + t.mean()
        return {"cg": np.abs(p - t).mean(), "cg_matched": np.abs(matched - t).mean(), "sd_pred": p.std()}
    rows = []
    for s in SEEDS:
        sa, sb = stat(f"{a}_s{s}"), stat(f"{b}_s{s}")
        rows.append({"A": a, "B": b, "seed": s, **{k: sa[k] - sb[k] for k in sa}})
    return rows


def stratified(groups: np.ndarray) -> list:
    rows = []
    for label, prefix in STRATIFIED:
        per_run = [group_stats(load_ab(r)["conf"], groups) for r in runs_of(prefix)]
        ratio = np.array([g["pred_share"] / g["gt_share"] for g in per_run])
        recall = np.array([g["recall"] for g in per_run])
        for k, name in enumerate(GROUP_NAMES):
            rows.append({"method": label, "n_runs": len(per_run), "group": name,
                         "gt_share": per_run[0]["gt_share"][k],
                         "ratio_mean": ratio[:, k].mean(), "ratio_std": ratio[:, k].std(ddof=1) if len(per_run) > 1 else 0.0,
                         "recall_mean": recall[:, k].mean(), "recall_std": recall[:, k].std(ddof=1) if len(per_run) > 1 else 0.0})
    return rows


def write_csv(name: str, rows: list):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    os.makedirs(OUT, exist_ok=True)
    T, TP = read_table("table.csv"), read_table("table_places.csv")

    seed_rows, image_rows = [], []
    for a, b in COMPARISONS:
        print(f"\n=== {a} vs {b} ===")
        for split, tab, metrics in [("coco", T, SEED_METRICS), ("places", TP, PLACES_METRICS)]:
            for m in metrics:
                r = seed_level(tab, a, b, m)
                seed_rows.append({"A": a, "B": b, "split": split, "metric": m, **r})
                print(f"  seed  {split:6s} {m:18s} diff {r['diff_mean']:+9.4f}  [{r['diffs']}]"
                      f"  p_t={r['p_t']:.3f}{'  (same sign)' if r['same_sign'] else ''}")
        for r in image_level(a, b):
            image_rows.append(r)
            print(f"  image coco   {r['metric']:18s} diff {r['diff_mean']:+9.4f}  median {r['diff_median']:+.4f}"
                  f"  A better on {100 * r['frac_A_better']:.1f}% of images  p_W={r['p_wilcoxon']:.2g}"
                  f"  (max over seeds {r['p_wilcoxon_max_over_seeds']:.2g})")

    decomp = [r for a, b in COMPARISONS[:2] for r in gap_decomposition(a, b)]
    print("\n=== colourfulness-gap decomposition (A - B per seed) ===")
    for r in decomp:
        print(f"  {r['A']} vs {r['B']} s{r['seed']}: CG {r['cg']:+.3f}, after matching mean and spread "
              f"{r['cg_matched']:+.3f}, spread of C(pred) {r['sd_pred']:+.3f}")

    groups = rarity_groups(np.load(PRIOR)["p"])
    strat = stratified(groups)
    print("\n=== rarity-stratified (COCO-5k): pred/GT pixel share | recall ===")
    for r in strat:
        print(f"  {r['method']:30s} {r['group']:9s} GT share {r['gt_share']:.4f}  "
              f"ratio {r['ratio_mean']:.3f}±{r['ratio_std']:.3f}  recall {r['recall_mean']:.4f}±{r['recall_std']:.4f}")

    write_csv("paired_seed.csv", seed_rows)
    write_csv("paired_image.csv", image_rows)
    write_csv("stratified.csv", strat)
    write_csv("gap_decomposition.csv", decomp)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
