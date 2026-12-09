"""Zhang et al. outputs (mean and annealed-mean decoding) for the six images of the qualitative figure.

The qualitative grid (results/drive/figures/qualitative.png, made by eval/figures.py on Colab) shows the
test images at positions linspace(0, 4999, 6) of the COCO test list (= sorted val2017) and was rendered
with the released mean decoding of Zhang et al. This script recomputes that column on the CPU with both
decodings, so that the report can show the annealed mean used in its tables:

    .venv/bin/python "final report/zhang_qualitative.py" --coco_root data/coco

Only the six images val2017/000000000139, 119233, 229747, 347456, 463037, 581781 are needed. Output:
results/drive/figures/zhang_cells.npz with uint8 arrays "gt", "mean", "annealed" of shape (6, 256, 256, 3).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.baselines.zhang import ANNEALED_T, load_zhang          # noqa: E402
from src.data.color import lab_to_rgb_normalized                # noqa: E402
from src.data.dataset import ImageListDataset                   # noqa: E402
from src.train import to_Lab_norm                               # noqa: E402

FILES = ["val2017/000000000139.jpg", "val2017/000000119233.jpg", "val2017/000000229747.jpg",
         "val2017/000000347456.jpg", "val2017/000000463037.jpg", "val2017/000000581781.jpg"]
OUT = os.path.join(ROOT, "results", "drive", "figures", "zhang_cells.npz")


def to_uint8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_root", required=True, help="folder that contains val2017/")
    args = ap.parse_args()
    lst = os.path.join(os.path.dirname(OUT), "zhang_cells_list.txt")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(lst, "w") as f:
        f.write("\n".join(FILES) + "\n")
    ds = ImageListDataset(args.coco_root, lst, 256, train=False)          # same test transform as evaluation
    rgb = torch.stack([ds[i] for i in range(len(ds))])
    L, ab = to_Lab_norm(rgb)
    out = {"gt": to_uint8(lab_to_rgb_normalized(L, ab))}
    for key, T in [("mean", 1.0), ("annealed", ANNEALED_T)]:
        out[key] = to_uint8(lab_to_rgb_normalized(L, load_zhang("cpu", T=T)(L)))
    np.savez_compressed(OUT, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
