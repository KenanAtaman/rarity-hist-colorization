"""Figures for the report and the progress presentation.

    # qualitative grid: rows = test images, columns = gray | each model | ground truth
    python -m eval.figures qualitative --runs vanilla_pix2pix:Pix2Pix ours_full:Ours --zhang --n 6

    # empirical ab prior and rarity weights
    python -m eval.figures prior --prior_path artifacts/prior_K32_g0.5.npz

    # training curves (from results/<name>/log.csv)
    python -m eval.figures curves --runs vanilla_pix2pix:Pix2Pix ours_full:Ours

Runs are given as  <result folder name>[:<label>].  Output goes to results/figures/.
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import load_config
from src.data.color import lab_to_rgb_normalized
from src.data.dataset import ImageListDataset


def _parse_runs(runs):
    return [(r.split(":")[0], r.split(":")[-1]) for r in runs]


def _existing(cfg, runs, filename):
    """Keep only runs whose results folder has `filename`; warn about the others."""
    keep = []
    for name, label in runs:
        if os.path.exists(os.path.join(cfg.results_dir, name, filename)):
            keep.append((name, label))
        else:
            print(f"skipping {name}: no {filename} yet")
    return keep


def _epoch_rows(run_dir):
    """Rows of log.csv as dicts. Older train.py versions wrote zeros for the training losses
    in log.csv; in that case the per-epoch means are rebuilt from the TensorBoard scalars."""
    with open(os.path.join(run_dir, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    train_keys = ("loss_D", "loss_G", "gan", "l1", "hist", "col")
    if rows and all(float(r[k]) == 0 for r in rows for k in train_keys) and os.path.isdir(os.path.join(run_dir, "tb")):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(os.path.join(run_dir, "tb"), size_guidance={"scalars": 0}); ea.Reload()
        prev = 0
        for r in rows:                                  # epoch e covers steps (prev, step_e]
            end = int(r["step"])
            for k in train_keys:
                tag = f"train/{k}"
                if tag in ea.Tags()["scalars"]:
                    v = [e.value for e in ea.Scalars(tag) if prev < e.step <= end]
                    r[k] = str(float(np.mean(v))) if v else "0"
            prev = end
    return rows


def qualitative(cfg, runs, zhang: bool, n: int, out: str, ckpt: str = "last"):
    from eval.evaluate import load_generator
    from src.train import to_Lab_norm
    ds = ImageListDataset(cfg.data_root, cfg.test_list, cfg.image_size, train=False)
    idx = np.linspace(0, len(ds) - 1, n).astype(int)          # evenly spread, deterministic
    rgb = torch.stack([ds[i] for i in idx])
    L, ab = to_Lab_norm(rgb)
    cols = [("Input (L)", lab_to_rgb_normalized(L, torch.zeros_like(ab)))]
    with torch.no_grad():
        for name, label in _existing(cfg, runs, f"{ckpt}.pt"):
            c = type(cfg)(**{**cfg.__dict__, "name": name})
            cols.append((label, lab_to_rgb_normalized(L, load_generator(c, ckpt, "ours", "cpu")(L))))
        if zhang:
            cols.append(("Zhang et al.", lab_to_rgb_normalized(L, load_generator(cfg, ckpt, "zhang", "cpu")(L))))
    cols.append(("Ground truth", lab_to_rgb_normalized(L, ab)))

    fig, axes = plt.subplots(n, len(cols), figsize=(2.2 * len(cols), 2.2 * n), squeeze=False)
    for j, (title, imgs) in enumerate(cols):
        for i in range(n):
            axes[i, j].imshow(imgs[i].permute(1, 2, 0).clamp(0, 1).numpy()); axes[i, j].axis("off")
        axes[0, j].set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def prior_figure(prior_path: str, out: str):
    """Smoothed prior and rarity weights. Bins never observed in the training split (p = 0,
    mostly out-of-gamut ab pairs) are masked in grey: they receive the maximum weight, but no
    ground-truth pixel ever falls there, so showing them in the brightest colour is misleading."""
    pr = np.load(prior_path)
    p_t, w = pr["p_tilde"], pr["w_k"]
    seen = pr["p"] > 0 if "p" in pr.files else np.ones_like(p_t, dtype=bool)
    K = p_t.shape[0]
    ext = [-110, 110, -110, 110]       # ab axes in Lab units; array index (a, b) -> a is rows
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a_, m, title in [(ax[0], np.log10(p_t + 1e-8), r"$\log_{10}\ \tilde p$ (smoothed ab prior, train split)"),
                         (ax[1], np.log10(w), r"$\log_{10}\ w_k$ (rarity weights)")]:
        cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("0.85")
        im = a_.imshow(np.ma.masked_where(~seen, m).T, origin="lower", extent=ext, cmap=cmap)
        a_.set_xlabel("a"); a_.set_ylabel("b"); a_.set_title(title, fontsize=10)
        fig.colorbar(im, ax=a_, fraction=0.046)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


CURVE_KEYS = {"loss_G": "Generator loss", "l1": "L1 (train)", "hist": "L_hist (train)", "val_l1": "L1 (val)"}


def curves(cfg, runs, out: str, panels=("loss_G", "l1", "hist", "val_l1")):
    """Per-epoch curves; `panels` picks the log.csv columns (the report drops loss_G, whose
    level mostly reflects which extra terms a run adds rather than how well it trains)."""
    keys = [(k, CURVE_KEYS[k]) for k in panels]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6))
    handles = {}
    # One fixed colour per run (by its position in --runs), so a run has the same colour in
    # every panel even when it is missing from one of them (e.g. vanilla has no L_hist).
    for i, (name, label) in enumerate(_existing(cfg, runs, "log.csv")):
        rows = _epoch_rows(os.path.join(cfg.results_dir, name))
        ep = [int(r["epoch"]) for r in rows]
        for ax, (k, _) in zip(axes, keys):
            vals = [float(r[k]) for r in rows]
            if any(v != 0 for v in vals):                      # skip terms a run does not use
                (line,) = ax.plot(ep, vals, color=f"C{i}", label=label, linewidth=1.8)
                handles[label] = line
    for ax, (_, t) in zip(axes, keys):
        ax.set_title(t, fontsize=13); ax.set_xlabel("epoch", fontsize=12); ax.tick_params(labelsize=11)
    # A single legend below the panels, so it never covers the curves.
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out, dpi=200); plt.close(fig)


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("kind", choices=["qualitative", "prior", "curves"])
    pre.add_argument("--runs", nargs="*", default=[])
    pre.add_argument("--zhang", action="store_true")
    pre.add_argument("--n", type=int, default=6)
    pre.add_argument("--ckpt", default="last")
    pre.add_argument("--panels", nargs="*", default=list(CURVE_KEYS), choices=list(CURVE_KEYS))
    known, rest = pre.parse_known_args()
    cfg = load_config(rest)
    out_dir = os.path.join(cfg.results_dir, "figures"); os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{known.kind}.png")
    if known.kind == "qualitative":
        qualitative(cfg, _parse_runs(known.runs), known.zhang, known.n, out, known.ckpt)
    elif known.kind == "prior":
        prior_figure(cfg.prior_path, out)
    else:
        curves(cfg, _parse_runs(known.runs), out, known.panels)
    print("saved", out)
