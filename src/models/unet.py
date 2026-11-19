"""U-Net generator G: L -> ab, as in Pix2Pix (Isola et al., CVPR 2017).

Architecture follows the official PyTorch Pix2Pix repository
(github.com/junyanz/pytorch-CycleGAN-and-pix2pix, BSD license), `unet_256`:
8 down-sampling blocks (256 -> 1) and 8 up-sampling blocks with skip connections,
BatchNorm, dropout(0.5) in the three innermost decoder blocks. We re-implemented it
compactly (no behavioural change) so that every group member can read it.

Input : L  (B, 1, 256, 256), normalised to [-1, 1]
Output: ab (B, 2, 256, 256), tanh, normalised to [-1, 1]
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Block(nn.Module):
    """One U-Net level: down -> (submodule) -> up, with a skip connection around it."""

    def __init__(self, outer_nc: int, inner_nc: int, sub: nn.Module | None = None,
                 outermost: bool = False, innermost: bool = False, dropout: bool = False,
                 in_nc: int | None = None):
        super().__init__()
        self.outermost = outermost
        in_nc = in_nc or outer_nc
        down_conv = nn.Conv2d(in_nc, inner_nc, 4, 2, 1, bias=False)

        if outermost:
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, 2, 1), nn.Tanh()]
            layers = [down_conv] + ([sub] if sub is not None else []) + up
        elif innermost:
            down = [nn.LeakyReLU(0.2, True), down_conv]
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner_nc, outer_nc, 4, 2, 1, bias=False),
                  nn.BatchNorm2d(outer_nc)]
            layers = down + up
        else:
            down = [nn.LeakyReLU(0.2, True), down_conv, nn.BatchNorm2d(inner_nc)]
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, 2, 1, bias=False),
                  nn.BatchNorm2d(outer_nc)]
            layers = down + [sub] + up + ([nn.Dropout(0.5)] if dropout else [])
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.model(x)
        return y if self.outermost else torch.cat([x, y], dim=1)   # skip connection


class UNetGenerator(nn.Module):
    def __init__(self, in_nc: int = 1, out_nc: int = 2, num_downs: int = 8, ngf: int = 64):
        super().__init__()
        # Build from the bottleneck outwards.
        block = _Block(ngf * 8, ngf * 8, innermost=True)
        for _ in range(num_downs - 5):                       # 3 inner blocks with dropout
            block = _Block(ngf * 8, ngf * 8, sub=block, dropout=True)
        block = _Block(ngf * 4, ngf * 8, sub=block)
        block = _Block(ngf * 2, ngf * 4, sub=block)
        block = _Block(ngf, ngf * 2, sub=block)
        self.model = _Block(out_nc, ngf, sub=block, outermost=True, in_nc=in_nc)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return self.model(L)
