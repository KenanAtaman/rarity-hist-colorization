"""Print-ready figures for the final report (IEEE two-column).

Run from the repository root with the project venv:

    .venv/bin/python "final report/make_figures.py"

Inputs (all produced by the Colab runs and synced to results/drive/):
    results/drive/table.csv                 per-run metrics (COCO-5k)
    results/drive/<run>/log.csv             per-epoch training logs
    results/drive/figures/qualitative.png   9-column qualitative grid (eval/figures.py)
    results/drive/figures/zhang_cells.npz   Zhang et al. column with mean / annealed decoding (zhang_qualitative.py)
    artifacts/prior_K32_g0.5.npz            training-split ab prior and rarity weights
    results/drive/<run>/ab_stats.npz        GT-bin x predicted-bin counts (eval/ab_stats.py)

Outputs go to final report/figures/.
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.ticker
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # paired_stats.py lives next to this file
from src.data.color import normalize_lab, rgb_to_lab          # noqa: E402
from src.losses.soft_hist import soft_histograms               # noqa: E402

RES = os.path.join(ROOT, "results", "drive")
OUT = os.path.join(ROOT, "final report", "figures")
PRIOR = os.path.join(ROOT, "artifacts", "prior_K32_g0.5.npz")
EXT = [-110, 110, -110, 110]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})

# Fixed colour per method, shared by every figure.
COLORS = {"Pix2Pix": "C0", "Unweighted hist.": "C1", "Colorfulness": "C2", "Ours": "C3",
          "L1-only": "C4", "L1-only + $L_{hist}$": "C5"}

# Cell boxes of results/drive/figures/qualitative.png (3960 x 2640 px, 9 columns x 6 rows).
QCOLS = ["Input", "Pix2Pix", "Unweighted hist.", "Colorfulness", "Ours", "L1-only",
         "L1-only + $L_{hist}$", "Zhang\net al.", "Ground\ntruth"]
QX = [33, 470, 907, 1343, 1780, 2217, 2653, 3090, 3527]
QY = [66, 495, 924, 1353, 1781, 2210]
CELL = 400


def table():
    with open(os.path.join(RES, "table.csv")) as f:
        return {r["run"]: {k: float(v) for k, v in r.items() if k != "run"} for r in csv.DictReader(f)}


def cell(img: Image.Image, row: int, col: str) -> np.ndarray:
    x, y = QX[QCOLS.index(col)], QY[row]
    return np.asarray(img.crop((x, y, x + CELL, y + CELL)).convert("RGB").resize((256, 256), Image.BICUBIC))


def ab_hist(rgb: np.ndarray, K: int = 32) -> np.ndarray:
    """Global soft ab histogram of an RGB uint8 image (same code as the loss)."""
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
    _, ab = normalize_lab(rgb_to_lab(t))
    return soft_histograms(ab, K=K, sigma=0.75, grid=1)[0, 0].numpy()


def teaser():
    """Fig. 1: images of one test scene and their global ab histograms + the rarity weights."""
    img = Image.open(os.path.join(RES, "figures", "qualitative.png"))
    row = 5                                              # fruit-stand scene (vivid, many rare bins)
    show = ["L1-only", "Pix2Pix", "Ours", "Ground truth"]
    pr = np.load(PRIOR)
    seen = pr["p"] > 0
    fig, ax = plt.subplots(2, 5, figsize=(7.0, 2.95),
                           gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08, "wspace": 0.06})
    ax[0, 0].imshow(cell(img, row, "Input")); ax[0, 0].set_title("Input $L$")
    for j, name in enumerate(show, start=1):
        rgb = cell(img, row, "Ground\ntruth" if name == "Ground truth" else name)
        ax[0, j].imshow(rgb); ax[0, j].set_title(name)
        h = ab_hist(rgb)
        ax[1, j].imshow(np.log10(h + 1e-6).T, origin="lower", extent=EXT, cmap="magma", vmin=-6, vmax=-0.5)
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("0.85")
    ax[1, 0].imshow(np.ma.masked_where(~seen, np.log10(pr["w_k"])).T, origin="lower", extent=EXT, cmap=cmap)
    ax[1, 0].text(0.04, 0.95, "rarity weights $w_k$", transform=ax[1, 0].transAxes, va="top", fontsize=7)
    for a in ax[0]:
        a.axis("off")
    for a in ax[1]:
        a.set_xticks([]); a.set_yticks([])
        a.set_aspect("equal")
    # 4x4 grid on the ground truth: the local histograms of L_hist are computed on these patches.
    for k in range(1, 4):
        ax[0, 4].axhline(k * 64 - 0.5, color="w", lw=0.6, alpha=0.8)
        ax[0, 4].axvline(k * 64 - 0.5, color="w", lw=0.6, alpha=0.8)
    fig.savefig(os.path.join(OUT, "teaser.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def prior():
    pr = np.load(PRIOR)
    seen = pr["p"] > 0
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75))
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("0.85")
    for a, m, t in [(ax[0], np.log10(pr["p_tilde"] + 1e-8), r"$\log_{10}\tilde p$"),
                    (ax[1], np.log10(pr["w_k"]), r"$\log_{10} w_k$")]:
        im = a.imshow(np.ma.masked_where(~seen, m).T, origin="lower", extent=EXT, cmap=cmap)
        a.set_title(t); a.set_xlabel("$a$", labelpad=1)
        a.set_xticks([-100, 0, 100]); a.set_yticks([-100, 0, 100])
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
    ax[0].set_ylabel("$b$", labelpad=0)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(os.path.join(OUT, "prior.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


CURVE_RUNS = [("vanilla_e40_s0", "Pix2Pix"), ("hist_global_unweighted_e40_s0", "Unweighted hist."),
              ("ddcolor_colorfulness_e40_s0", "Colorfulness"), ("ours_e40_s0", "Ours"),
              ("l1only_e40_s0", "L1-only"), ("l1only_hist_e40_s0", "L1-only + $L_{hist}$")]


def curves_full():
    """Supplementary: training L1, training L_hist and validation L1 of the six seed-0 runs."""
    keys = [("l1", "$L_{L1}$ (train)"), ("hist", "$L_{hist}$ (train)"), ("val_l1", "$L_{L1}$ (validation)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
    handles = {}
    for name, label in CURVE_RUNS:
        with open(os.path.join(RES, name, "log.csv")) as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) + 1 for r in rows]
        for ax, (k, _) in zip(axes, keys):
            v = [float(r[k]) for r in rows]
            if any(x != 0 for x in v):
                (ln,) = ax.plot(ep, v, color=COLORS[label], lw=1.2, label=label)
                handles[label] = ln
    for ax, (_, t) in zip(axes, keys):
        ax.set_title(t); ax.set_xlabel("epoch", labelpad=1); ax.grid(alpha=0.25, lw=0.5)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "curves_full.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def curves():
    runs = CURVE_RUNS
    keys = [("l1", "$L_{L1}$ (train)"), ("hist", "$L_{hist}$ (train)")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0))
    handles = {}
    for name, label in runs:
        with open(os.path.join(RES, name, "log.csv")) as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) + 1 for r in rows]
        for ax, (k, _) in zip(axes, keys):
            v = [float(r[k]) for r in rows]
            if any(x != 0 for x in v):
                (ln,) = ax.plot(ep, v, color=COLORS[label], lw=1.2, label=label)
                handles[label] = ln
    for ax, (_, t) in zip(axes, keys):
        ax.set_title(t); ax.set_xlabel("epoch", labelpad=1); ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=6)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1), pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "curves.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def seeds():
    """Paired per-seed comparison of Pix2Pix and Ours (COCO-5k, 40 epochs)."""
    T = table()
    metrics = [("fid", "FID $\\downarrow$"), ("colorfulness_gap", "Colorf. gap $\\downarrow$"),
               ("hist_intersection", "Hist. int. $\\uparrow$")]
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.55))
    for ax, (m, t) in zip(axes, metrics):
        for s, mk in zip(range(3), ["o", "s", "^"]):
            a, b = T[f"vanilla_e40_s{s}"][m], T[f"ours_e40_s{s}"][m]
            ax.plot([0, 1], [a, b], color="0.6", lw=0.8, zorder=1)
            ax.scatter([0], [a], color=COLORS["Pix2Pix"], marker=mk, s=14, zorder=2)
            ax.scatter([1], [b], color=COLORS["Ours"], marker=mk, s=14, zorder=2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pix2Pix", "Ours"])
        ax.set_xlim(-0.4, 1.4); ax.set_title(t); ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.tick_params(axis="y", labelsize=6)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    # legend for the marker shapes (one shape per seed), in neutral gray
    handles = [matplotlib.lines.Line2D([], [], color="0.3", marker=mk, ls="none", ms=3.5, label=f"seed {s}")
               for s, mk in zip(range(3), ["o", "s", "^"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.2, w_pad=0.5)
    fig.savefig(os.path.join(OUT, "seeds.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def stratified_fig():
    """Rarity-stratified ab statistics: predicted / GT pixel share and recall per rarity group
    (groups of training-prior bins by cumulative mass; mean +- std over 3 seeds)."""
    from paired_stats import GROUP_NAMES, stratified
    from eval.ab_stats import rarity_groups
    rows = stratified(rarity_groups(np.load(PRIOR)["p"]))
    show = [("Pix2Pix", "Pix2Pix", "C0", "-", "o"),
            ("Rarity off", "Ours, rarity off", "C3", "--", "o"),
            ("Ours", "Ours", "C3", "-", "o"),
            ("L1-only", "$L_1$-only", "C4", "-", "s"),
            ("L1-only + L_hist, rarity off", "$L_1$-only + $L_{hist}$, rarity off", "C5", "--", "s"),
            ("L1-only + L_hist", "$L_1$-only + $L_{hist}$", "C5", "-", "s"),
            ("Zhang et al.", "Zhang et al.", "0.35", ":", "^")]
    x = np.arange(len(GROUP_NAMES))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    handles = []
    dodge = np.linspace(-0.15, 0.15, len(show))         # small x offsets so overlapping lines stay visible
    for (key, label, col, ls, mk), dx in zip(show, dodge):
        r = [row for row in rows if row["method"] == key]
        for ax, m in zip(axes, ["ratio", "recall"]):
            mean = np.array([q[f"{m}_mean"] for q in r]); std = np.array([q[f"{m}_std"] for q in r])
            h = ax.errorbar(x + dx, mean, yerr=std, color=col, ls=ls, marker=mk, ms=3, lw=1.0,
                            capsize=1.5, elinewidth=0.6, label=label)
        handles.append(h)
    axes[0].axhline(1.0, color="k", lw=0.6, alpha=0.5)
    axes[0].set_title("predicted / GT pixel share"); axes[1].set_title("recall")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(["rarest\n5%", "5-20%", "20-50%", "50-\n100%"], fontsize=6)
        ax.set_yscale("log"); ax.grid(alpha=0.25, lw=0.5); ax.tick_params(axis="y", labelsize=6)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=6, handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.27, 1, 1), pad=0.2, w_pad=0.6)
    fig.savefig(os.path.join(OUT, "stratified.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


ZHANG_CELLS = os.path.join(RES, "figures", "zhang_cells.npz")


def qualitative():
    """Fig. 4: the 9x6 grid re-drawn from the cells of qualitative.png with print-size column titles.
    The Zhang et al. column of qualitative.png uses the released mean decoding; it is replaced by the
    annealed-mean decoding of the paper (used in all tables), recomputed by zhang_qualitative.py."""
    img = Image.open(os.path.join(RES, "figures", "qualitative.png"))
    annealed = np.load(ZHANG_CELLS)["annealed"]
    titles = ["Input $L$", "Pix2Pix", "Unweighted\nhist.", "Colorfulness", "Ours", "$L_1$-only",
              "$L_1$-only\n$+\\,\\mathcal{L}_{\\mathrm{hist}}$", "Zhang\net al.", "Ground\ntruth"]
    fig, ax = plt.subplots(len(QY), len(QCOLS), figsize=(7.0, 4.95),
                           gridspec_kw={"hspace": 0.03, "wspace": 0.03})
    for r in range(len(QY)):
        for c, col in enumerate(QCOLS):
            x, y = QX[c], QY[r]
            if col == "Zhang\net al.":
                cell_img = Image.fromarray(annealed[r]).resize((CELL, CELL), Image.BICUBIC)
            else:
                cell_img = img.crop((x, y, x + CELL, y + CELL)).convert("RGB")
            ax[r, c].imshow(np.asarray(cell_img))
            ax[r, c].axis("off")
    for c, t in enumerate(titles):
        ax[0, c].set_title(t, fontsize=7, pad=2, va="bottom")
    # JPEG at 600 dpi keeps roughly the source resolution of each cell (~2 MB) while titles stay sharp in print.
    fig.savefig(os.path.join(OUT, "qualitative.jpg"), dpi=600, bbox_inches="tight", pad_inches=0.02,
                pil_kwargs={"quality": 92, "subsampling": 0})
    plt.close(fig)


def zhang_decoding():
    """Supplementary: Zhang et al. with the released mean decoding and the paper's annealed mean."""
    z = np.load(ZHANG_CELLS)
    rows = [("mean", "Zhang et al.\nmean"), ("annealed", "Zhang et al.\nannealed mean"), ("gt", "Ground\ntruth")]
    fig, ax = plt.subplots(len(rows), 6, figsize=(7.0, 3.75), gridspec_kw={"hspace": 0.03, "wspace": 0.03})
    for i, (key, label) in enumerate(rows):
        for j in range(6):
            ax[i, j].imshow(z[key][j]); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
        ax[i, 0].set_ylabel(label, fontsize=7)
    fig.savefig(os.path.join(OUT, "zhang_decoding.jpg"), dpi=400, bbox_inches="tight", pad_inches=0.02,
                pil_kwargs={"quality": 92, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn in (teaser, curves, stratified_fig, qualitative,      # main report
               prior, seeds, curves_full, zhang_decoding):                       # supplementary material
        fn(); print("done", fn.__name__)
