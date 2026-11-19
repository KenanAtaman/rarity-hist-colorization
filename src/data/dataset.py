"""COCO image dataset. Returns RGB tensors in [0, 1]; Lab conversion happens on the GPU.

Splits (see scripts/make_splits.py): 24k train / 1k val taken from COCO train2017,
5k test = COCO val2017. A split is a text file with one image path per line,
relative to `data_root`.
"""
from __future__ import annotations

import os
import random

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def read_list(path: str):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


class ImageListDataset(Dataset):
    """train=True : resize shorter side to size*1.125, random crop `size`, random h-flip
       train=False: resize shorter side to `size`, centre crop (deterministic)"""

    def __init__(self, root: str, list_file: str, size: int = 256, train: bool = False):
        self.root, self.size, self.train = root, size, train
        self.files = read_list(list_file)

    def __len__(self):
        return len(self.files)

    def _resize(self, img: Image.Image, short: int) -> Image.Image:
        w, h = img.size
        s = short / min(w, h)
        return img.resize((max(short, round(w * s)), max(short, round(h * s))), Image.BICUBIC)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.files[i])).convert("RGB")
        if self.train:
            img = self._resize(img, int(self.size * 1.125))
            w, h = img.size
            x, y = random.randint(0, w - self.size), random.randint(0, h - self.size)
            img = img.crop((x, y, x + self.size, y + self.size))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            img = self._resize(img, self.size)
            w, h = img.size
            x, y = (w - self.size) // 2, (h - self.size) // 2
            img = img.crop((x, y, x + self.size, y + self.size))
        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        return arr.view(self.size, self.size, 3).permute(2, 0, 1).float() / 255.0


def make_loader(cfg, list_file: str, train: bool, batch_size: int | None = None) -> DataLoader:
    ds = ImageListDataset(cfg.data_root, list_file, cfg.image_size, train)
    return DataLoader(ds, batch_size=batch_size or cfg.batch_size, shuffle=train,
                      num_workers=cfg.num_workers, drop_last=train, pin_memory=True,
                      persistent_workers=cfg.num_workers > 0)
