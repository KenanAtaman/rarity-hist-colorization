"""Single flat config for every experiment.

Why flat: every ablation in the proposal is one flag (rarity on/off, grid, K,
sigma, gamma, lambda_h ...). A YAML file sets defaults for a run and any field
can be overridden on the command line, e.g.

    python -m src.train --config configs/ours_full.yaml --grid 8 --lambda_h 5

Flags are generated automatically from the dataclass below, so adding a new
field here automatically adds the CLI flag.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, fields
from typing import Optional

import yaml


@dataclass
class Config:
    # ---- run bookkeeping -------------------------------------------------
    name: str = "debug"              # results go to results/<name>/
    seed: int = 0
    results_dir: str = "results"

    # ---- data ------------------------------------------------------------
    data_root: str = "data/coco"     # folder containing the COCO 2017 images
    train_list: str = "artifacts/splits/coco_train.txt"
    val_list: str = "artifacts/splits/coco_val.txt"
    test_list: str = "artifacts/splits/coco_test.txt"   # COCO val2017 (5k); use a Places365 list for OOD
    image_size: int = 256
    batch_size: int = 16
    num_workers: int = 2

    # ---- histogram loss (all ablation flags live here) -------------------
    lambda_h: float = 0.0            # 0 => histogram loss disabled (vanilla Pix2Pix)
    rarity: bool = True              # True: weight bins by w_k; False: w_k = 1
    multiscale: bool = True          # True: global + PxP patches; False: global only
    grid: int = 4                    # patch grid (4 -> 4x4 = 16 patches, 8 -> 64)
    K: int = 32                      # histogram resolution K x K
    sigma: float = 0.75              # soft-histogram Gaussian std, in BIN WIDTHS
    gamma: float = 0.5               # rarity/uniform mixing (used when computing w_k)
    prior_sigma: float = 0.75        # smoothing of the empirical prior p -> p_tilde (bin widths)
    beta: float = 1.0                # weight of the patch term vs. the global term
    eps: float = 1e-8                # inside sqrt of the Hellinger distance
    prior_path: str = "artifacts/prior_K32_g0.5.npz"

    # ---- other baselines -------------------------------------------------
    lambda_colorful: float = 0.0     # >0 => DDColor-style colorfulness loss

    # ---- Pix2Pix ---------------------------------------------------------
    lambda_gan: float = 1.0          # 0 => no discriminator at all ("L1-only" regression baseline)
    lambda_l1: float = 100.0
    lr: float = 2e-4
    beta1: float = 0.5
    epochs: int = 20
    log_every: int = 100
    lr_decay: bool = True            # linear decay to 0 over the second half of training (Pix2Pix default)
    max_steps: int = 0               # >0: stop after this many steps (smoke tests)
    resume: bool = True              # continue from results/<name>/last.pt if it exists
    ckpt_minutes: float = 10.0       # also save last.pt every N minutes inside an epoch (0 = epoch end only)
    device: str = "auto"             # "auto" -> cuda if available
    n_samples: int = 8               # colourisations saved after every epoch


def _str2bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if v.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def load_config(argv: Optional[list] = None) -> Config:
    """Defaults < YAML file (--config) < explicit command-line flags."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, rest = pre.parse_known_args(argv)

    base = Config()
    if known.config:
        with open(known.config) as f:
            data = yaml.safe_load(f) or {}
        unknown = set(data) - {f.name for f in fields(Config)}
        if unknown:
            raise ValueError(f"Unknown keys in {known.config}: {sorted(unknown)}")
        base = dataclasses.replace(base, **data)

    parser = argparse.ArgumentParser(parents=[pre])
    for f in fields(Config):
        default = getattr(base, f.name)
        typ = _str2bool if isinstance(default, bool) else type(default)
        parser.add_argument(f"--{f.name}", type=typ, default=default)
    args = parser.parse_args(rest)
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
