import torch.nn as nn

from .patchgan import PatchGAN
from .unet import UNetGenerator


def init_weights(net: nn.Module, std: float = 0.02) -> nn.Module:
    """Pix2Pix initialisation: N(0, 0.02) for conv weights, N(1, 0.02) for BatchNorm scale."""
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, std)
            nn.init.zeros_(m.bias)
    net.apply(_init)
    return net


def build_models():
    """Return (generator, discriminator), freshly initialised."""
    return init_weights(UNetGenerator()), init_weights(PatchGAN())


__all__ = ["UNetGenerator", "PatchGAN", "init_weights", "build_models"]
