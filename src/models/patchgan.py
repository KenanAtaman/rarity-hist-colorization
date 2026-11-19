"""70x70 PatchGAN discriminator D (Pix2Pix, Isola et al., CVPR 2017).

Follows the official `NLayerDiscriminator(n_layers=3)`: it classifies overlapping
70x70 patches of the (L, ab) pair as real/fake and returns a grid of logits
(B, 1, 30, 30 for a 256x256 input). The sigmoid is folded into the loss
(BCEWithLogits) for numerical stability.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchGAN(nn.Module):
    def __init__(self, in_nc: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        layers = [nn.Conv2d(in_nc, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):                          # stride-2 blocks
            prev, mult = mult, min(2 ** n, 8)
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)               # one stride-1 block
        layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1, bias=False),
                   nn.BatchNorm2d(ndf * mult), nn.LeakyReLU(0.2, True),
                   nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([L, ab], dim=1))
