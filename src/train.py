"""Pix2Pix training with the optional histogram / colourfulness losses.

    python -m src.train --config configs/ours_full.yaml            # any flag can be overridden
    python -m src.train --config configs/ours_full.yaml --grid 8

Total generator objective (proposal Sec. III):
    L = L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist  (+ lambda_c * L_col for the DDColor baseline)
lambda_h = 0 and lambda_colorful = 0 gives vanilla Pix2Pix.

Outputs in results/<name>/: config.yaml, log.csv, last.pt (resumable), best.pt (lowest val L1),
tensorboard logs and samples/epoch_XXX.png (L | prediction | ground truth).
"""
from __future__ import annotations

import csv
import dataclasses
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision.utils import save_image

from .config import Config, load_config
from .data.color import lab_to_rgb_normalized, normalize_lab, rgb_to_lab
from .data.dataset import make_loader
from .losses.colorfulness import colorfulness_loss
from .losses.hist_loss import build_hist_loss
from .models import build_models


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available()
                        else ("cpu" if name == "auto" else name))


def to_Lab_norm(rgb: torch.Tensor):
    """RGB batch in [0,1] -> (L_n, ab_n), both normalised to ~[-1, 1]."""
    return normalize_lab(rgb_to_lab(rgb))


def generator_loss(cfg: Config, D, hist_loss, L, ab_real, ab_fake):
    """All generator-side terms. Returns (total, dict of the individual terms for logging)."""
    bce = F.binary_cross_entropy_with_logits
    logits = D(L, ab_fake)
    terms = {"gan": bce(logits, torch.ones_like(logits)),
             "l1": F.l1_loss(ab_fake, ab_real)}
    total = terms["gan"] + cfg.lambda_l1 * terms["l1"]
    if hist_loss is not None:
        terms["hist"] = hist_loss(ab_fake.float(), ab_real.float())
        total = total + cfg.lambda_h * terms["hist"]
    if cfg.lambda_colorful > 0:
        terms["col"] = colorfulness_loss(lab_to_rgb_normalized(L, ab_fake))
        total = total + cfg.lambda_colorful * terms["col"]
    return total, terms


def discriminator_loss(D, L, ab_real, ab_fake):
    bce = F.binary_cross_entropy_with_logits
    real, fake = D(L, ab_real), D(L, ab_fake.detach())
    return 0.5 * (bce(real, torch.ones_like(real)) + bce(fake, torch.zeros_like(fake)))


@torch.no_grad()
def validate(G, loader, device):
    """Mean L1 on ab (normalised units) over the validation split."""
    G.eval()
    tot, n = 0.0, 0
    for rgb in loader:
        L, ab = to_Lab_norm(rgb.to(device))
        tot += F.l1_loss(G(L), ab, reduction="sum").item(); n += ab.numel()
    G.train()
    return tot / n


@torch.no_grad()
def save_samples(G, rgb, path, device):
    G.eval()
    L, ab = to_Lab_norm(rgb.to(device))
    pred = lab_to_rgb_normalized(L, G(L))
    gray = lab_to_rgb_normalized(L, torch.zeros_like(ab))
    gt = lab_to_rgb_normalized(L, ab)
    save_image(torch.cat([gray, pred, gt]), path, nrow=rgb.shape[0])   # rows: L | pred | gt
    G.train()


def main(cfg: Config):
    device = pick_device(cfg.device)
    set_seed(cfg.seed)
    out = os.path.join(cfg.results_dir, cfg.name)
    os.makedirs(os.path.join(out, "samples"), exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f)

    train_dl = make_loader(cfg, cfg.train_list, train=True)
    val_dl = make_loader(cfg, cfg.val_list, train=False)
    fixed = next(iter(make_loader(cfg, cfg.val_list, False, batch_size=cfg.n_samples)))

    G, D = build_models()
    G, D = G.to(device), D.to(device)
    hist_loss = build_hist_loss(cfg)
    if hist_loss is not None:
        hist_loss = hist_loss.to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    decay_from = cfg.epochs // 2
    sched = [torch.optim.lr_scheduler.LambdaLR(
        o, lambda e: 1.0 if (not cfg.lr_decay or e < decay_from)
        else max(0.0, 1.0 - (e - decay_from) / max(1, cfg.epochs - decay_from)))
        for o in (opt_G, opt_D)]

    start_epoch, best, step = 0, float("inf"), 0
    last = os.path.join(out, "last.pt")
    if cfg.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_G.load_state_dict(ck["opt_G"]); opt_D.load_state_dict(ck["opt_D"])
        for s, st in zip(sched, ck["sched"]):
            s.load_state_dict(st)
        start_epoch, best, step = ck["epoch"] + 1, ck["best"], ck["step"]
        print(f"resumed from epoch {start_epoch}")

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(os.path.join(out, "tb"))
    log_path = os.path.join(out, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline=""); log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "step", "loss_D", "loss_G", "gan", "l1", "hist", "col", "val_l1", "time_s"])

    for epoch in range(start_epoch, cfg.epochs):
        t0, agg, cnt = time.time(), {}, 0
        for rgb in train_dl:
            L, ab = to_Lab_norm(rgb.to(device, non_blocking=True))
            fake = G(L)
            # ---- D step
            opt_D.zero_grad(set_to_none=True)
            lD = discriminator_loss(D, L, ab, fake)
            lD.backward(); opt_D.step()
            # ---- G step
            opt_G.zero_grad(set_to_none=True)
            lG, terms = generator_loss(cfg, D, hist_loss, L, ab, fake)
            lG.backward(); opt_G.step()

            step += 1; cnt += 1
            for k, v in {"loss_D": lD, "loss_G": lG, **terms}.items():
                agg[k] = agg.get(k, 0.0) + v.item()
            if step % cfg.log_every == 0:
                for k, v in agg.items():
                    tb.add_scalar(f"train/{k}", v / cnt, step)
                print(f"ep {epoch} step {step} " + " ".join(f"{k}={v / cnt:.4f}" for k, v in agg.items()),
                      flush=True)
                agg, cnt = {}, 0
            if cfg.max_steps and step >= cfg.max_steps:
                break

        val_l1 = validate(G, val_dl, device)
        tb.add_scalar("val/l1", val_l1, epoch)
        log.writerow([epoch, step] + [f"{(agg.get(k, 0.0) / max(cnt, 1)):.5f}" for k in
                      ("loss_D", "loss_G", "gan", "l1", "hist", "col")] + [f"{val_l1:.5f}", f"{time.time() - t0:.0f}"])
        log_f.flush()
        save_samples(G, fixed, os.path.join(out, "samples", f"epoch_{epoch:03d}.png"), device)
        if val_l1 < best:
            best = val_l1
            torch.save({"G": G.state_dict(), "epoch": epoch, "val_l1": val_l1}, os.path.join(out, "best.pt"))
        for s in sched:
            s.step()
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_G": opt_G.state_dict(),
                    "opt_D": opt_D.state_dict(), "sched": [s.state_dict() for s in sched],
                    "epoch": epoch, "best": best, "step": step}, last)
        print(f"== epoch {epoch} done: val_l1={val_l1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if cfg.max_steps and step >= cfg.max_steps:
            break
    tb.close(); log_f.close()


if __name__ == "__main__":
    main(load_config())
