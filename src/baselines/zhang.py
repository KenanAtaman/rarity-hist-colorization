"""Baseline (4): Zhang et al., "Colorful Image Colorization", ECCV 2016 (pretrained).

We re-declare the `eccv16` network so that the released weights load with
`strict=True` (module/parameter names must match the official `richzhang/colorization`
repository, MIT licence). Nothing is trained here: it is evaluated as-is.

Interface matches our generator: normalised L (B,1,H,W) in [-1,1] -> normalised ab
(B,2,H,W) in ~[-1,1] (we divide Zhang's ab by 110, the project convention).

Decoding: the network predicts a distribution over 313 quantised ab bins per pixel. The released
PyTorch model decodes it with the plain expectation (mean), which pulls colours toward gray.
The paper decodes with the "annealed mean" instead: the distribution is sharpened with a
temperature T (softmax of logits / T) before taking the expectation, with T = 0.38 as in
the paper. `load_zhang(T=...)` selects the decoding; T = 1 is the released mean.
"""
from __future__ import annotations

import torch
import torch.nn as nn

WEIGHTS_URL = "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth"


def _stage(chans, dilation=1, stride_last=False):
    """3 (or 2) conv+ReLU layers followed by BatchNorm, as in the official model."""
    layers = []
    for i, (cin, cout) in enumerate(zip(chans[:-1], chans[1:])):
        stride = 2 if (stride_last and i == len(chans) - 2) else 1
        layers += [nn.Conv2d(cin, cout, 3, stride, dilation, dilation=dilation, bias=True),
                   nn.ReLU(True)]
    layers.append(nn.BatchNorm2d(chans[-1]))
    return nn.Sequential(*layers)


class ZhangECCV16(nn.Module):
    def __init__(self, T: float = 1.0):
        super().__init__()
        self.T = T                                  # decoding temperature: 1 = mean, 0.38 = paper
        self.model1 = _stage([1, 64, 64], stride_last=True)
        self.model2 = _stage([64, 128, 128], stride_last=True)
        self.model3 = _stage([128, 256, 256, 256], stride_last=True)
        self.model4 = _stage([256, 512, 512, 512])
        self.model5 = _stage([512, 512, 512, 512], dilation=2)
        self.model6 = _stage([512, 512, 512, 512], dilation=2)
        self.model7 = _stage([512, 512, 512, 512])
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 313, 1, 1, 0))
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, 1, 0, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)

    def forward(self, L_n: torch.Tensor) -> torch.Tensor:
        # project-normalised L in [-1,1] -> Zhang's (L - 50) / 100, i.e. L_n / 2
        x = L_n / 2.0
        x = self.model1(x); x = self.model2(x); x = self.model3(x); x = self.model4(x)
        x = self.model5(x); x = self.model6(x); x = self.model7(x); x = self.model8(x)
        ab = self.upsample4(self.model_out(self.softmax(x / self.T)))   # in units of 110
        return ab                                              # == ab / 110 already


ANNEALED_T = 0.38                                   # temperature used in the paper


def load_zhang(device="cpu", T: float = 1.0) -> ZhangECCV16:
    """Download (cached by torch.hub) and load the pretrained weights; eval mode.
    T = 1: released decoding (mean); T = ANNEALED_T: annealed mean of the paper."""
    net = ZhangECCV16(T=T)
    state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu", check_hash=True)
    net.load_state_dict(state, strict=True)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(device).eval()
