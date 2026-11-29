"""Pix2Pix training with the optional histogram / colourfulness losses.

    python -m src.train --config configs/ours_full.yaml            # any flag can be overridden
    python -m src.train --config configs/ours_full.yaml --grid 8

Total generator objective (proposal Sec. III):
    L = lambda_gan * L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist  (+ lambda_c * L_col for the DDColor baseline)
lambda_h = 0 and lambda_colorful = 0 gives vanilla Pix2Pix (lambda_gan = 1).
lambda_gan = 0 drops the discriminator entirely: a plain L1 regression model ("L1-only"), the setting
in which regression losses are known to desaturate most.

Outputs in results/<name>/: config.yaml, log.csv, last.pt (resumable), best.pt (lowest val L1),
tensorboard logs and samples/epoch_XXX.png (L | prediction | ground truth).

Stopping safely: last.pt is written at the end of every epoch AND every `ckpt_minutes` minutes
inside an epoch, so a Colab disconnect loses at most a few minutes. Interrupting the run
(Colab stop button / Ctrl+C / SIGTERM) also writes last.pt before exiting. Re-running the same
command resumes, mid-epoch if needed. Checkpoints are written atomically (tmp file + rename), so a
kill during saving never corrupts the previous last.pt; a failed write (e.g. a Drive hiccup) is retried.

Non-finite loss (NaN / inf): the run stops at once WITHOUT saving, so last.pt keeps the last good
weights, and the process exits with code EXIT_NONFINITE (the run queue does not retry such runs).
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
import random
import signal
import sys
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

EXIT_NONFINITE = 3          # process exit code when the loss became NaN / inf


class NonFiniteLoss(RuntimeError):
    pass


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
    terms = {"l1": F.l1_loss(ab_fake, ab_real)}
    total = cfg.lambda_l1 * terms["l1"]
    if cfg.lambda_gan > 0:                         # L1-only runs never call D
        logits = D(L, ab_fake)
        terms["gan"] = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        total = total + cfg.lambda_gan * terms["gan"]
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


def save_atomic(obj, path: str, tries: int = 3, wait_s: float = 30.0):
    """torch.save to a temp file, then rename: the old file survives a crash during the write.
    A failed write (Google Drive sometimes drops a large write) is retried before giving up."""
    for attempt in range(1, tries + 1):
        try:
            torch.save(obj, path + ".tmp")
            os.replace(path + ".tmp", path)
            return
        except OSError as e:
            if attempt == tries:
                raise
            print(f"   save of {path} failed ({e}); retrying in {wait_s:.0f}s", flush=True)
            time.sleep(wait_s)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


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
    # Fixed images for the per-epoch sample grid (no worker processes: one batch only).
    fixed = next(iter(make_loader(dataclasses.replace(cfg, num_workers=0), cfg.val_list, False,
                                  batch_size=cfg.n_samples)))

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

    start_epoch, best, step, skip = 0, float("inf"), 0, 0
    last = os.path.join(out, "last.pt")
    if cfg.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_G.load_state_dict(ck["opt_G"]); opt_D.load_state_dict(ck["opt_D"])
        for s, st in zip(sched, ck["sched"]):
            s.load_state_dict(st)
        start_epoch, best, step = ck["epoch"] + 1, ck["best"], ck["step"]
        if ck.get("partial"):                    # saved in the middle of an epoch
            start_epoch, skip = ck["partial"]
        print(f"resumed at epoch {start_epoch}" + (f", batch {skip}" if skip else ""))

    def checkpoint(epoch_done: int, partial=None):
        """epoch_done: last fully finished epoch. partial: (epoch, batches done in it) or None."""
        save_atomic({"G": G.state_dict(), "D": D.state_dict(), "opt_G": opt_G.state_dict(),
                     "opt_D": opt_D.state_dict(), "sched": [s.state_dict() for s in sched],
                     "epoch": epoch_done, "best": best, "step": step, "partial": partial}, last)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(os.path.join(out, "tb"))
    log_path = os.path.join(out, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline=""); log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "step", "loss_D", "loss_G", "gan", "l1", "hist", "col", "val_l1", "time_s"])

    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    signal.signal(signal.SIGTERM, _raise_interrupt)   # treat SIGTERM like the stop button
    epoch, done, closed, t_ckpt = start_epoch, skip, False, time.time()
    try:
        for epoch in range(start_epoch, cfg.epochs):
            t0, agg, cnt, closed = time.time(), {}, 0, False
            ep_agg, ep_cnt = {}, 0                       # whole-epoch averages for log.csv
            # After a mid-epoch resume only the remaining number of batches is run. The loader is
            # shuffled, so these are a fresh random draw rather than exactly the missed images.
            n_batches, done = len(train_dl) - (skip if epoch == start_epoch else 0), \
                (skip if epoch == start_epoch else 0)
            for i, rgb in enumerate(train_dl):
                if i >= n_batches:
                    break
                L, ab = to_Lab_norm(rgb.to(device, non_blocking=True))
                fake = G(L)
                # ---- D step (skipped in L1-only runs)
                if cfg.lambda_gan > 0:
                    opt_D.zero_grad(set_to_none=True)
                    lD = discriminator_loss(D, L, ab, fake)
                    lD.backward(); opt_D.step()
                else:
                    lD = torch.zeros((), device=device)
                # ---- G step
                opt_G.zero_grad(set_to_none=True)
                lG, terms = generator_loss(cfg, D, hist_loss, L, ab, fake)
                lG.backward(); opt_G.step()
                # Stop on NaN / inf before anything is saved: last.pt keeps the last good weights.
                if not (math.isfinite(lG.item()) and math.isfinite(lD.item())):
                    raise NonFiniteLoss(f"non-finite loss at epoch {epoch}, step {step + 1}: "
                                        f"loss_G={lG.item()}, loss_D={lD.item()}")

                step += 1; cnt += 1; ep_cnt += 1; done += 1
                for k, v in {"loss_D": lD, "loss_G": lG, **terms}.items():
                    agg[k] = agg.get(k, 0.0) + v.item()
                    ep_agg[k] = ep_agg.get(k, 0.0) + v.item()
                if step % cfg.log_every == 0:
                    for k, v in agg.items():
                        tb.add_scalar(f"train/{k}", v / cnt, step)
                    print(f"ep {epoch} step {step} " + " ".join(f"{k}={v / cnt:.4f}" for k, v in agg.items()),
                          flush=True)
                    agg, cnt = {}, 0
                if cfg.ckpt_minutes > 0 and time.time() - t_ckpt > 60 * cfg.ckpt_minutes:
                    checkpoint(epoch - 1, (epoch, done)); t_ckpt = time.time()
                    print(f"   checkpoint saved (epoch {epoch}, batch {done}/{len(train_dl)})", flush=True)
                if cfg.max_steps and step >= cfg.max_steps:
                    break

            val_l1 = validate(G, val_dl, device)
            tb.add_scalar("val/l1", val_l1, epoch)
            # ep_agg, not agg: agg is reset every log_every steps, so it is empty at the epoch end
            # (after a mid-epoch resume, ep_agg covers only the batches run since the resume).
            log.writerow([epoch, step] + [f"{(ep_agg.get(k, 0.0) / max(ep_cnt, 1)):.5f}" for k in
                          ("loss_D", "loss_G", "gan", "l1", "hist", "col")] + [f"{val_l1:.5f}", f"{time.time() - t0:.0f}"])
            log_f.flush()
            save_samples(G, fixed, os.path.join(out, "samples", f"epoch_{epoch:03d}.png"), device)
            if val_l1 < best:
                best = val_l1
                save_atomic({"G": G.state_dict(), "epoch": epoch, "val_l1": val_l1}, os.path.join(out, "best.pt"))
            for s in sched:
                s.step()
            closed = True                        # epoch fully finished (LR already stepped)
            checkpoint(epoch); done = 0; t_ckpt = time.time()
            print(f"== epoch {epoch} done: val_l1={val_l1:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if cfg.max_steps and step >= cfg.max_steps:
                break
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # a second press must not kill the save
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if closed:                               # stopped while the end-of-epoch save was running
            checkpoint(epoch)
            print(f"\n!! stopped: saved last.pt after epoch {epoch}. Re-run the same command to resume.",
                  flush=True)
        elif done > 0:
            checkpoint(epoch - 1, (epoch, done))
            print(f"\n!! stopped: saved last.pt at epoch {epoch}, batch {done}/{len(train_dl)}. "
                  "Re-run the same command to resume.", flush=True)
        else:
            print("\n!! stopped at an epoch boundary: last.pt is already up to date.", flush=True)
    finally:
        tb.close(); log_f.close()
        for sig, h in old_handlers.items():
            signal.signal(sig, h)


if __name__ == "__main__":
    try:
        main(load_config())
    except NonFiniteLoss as e:
        print(f"\n!! {e}. last.pt was NOT overwritten. Not retrying: change the config.", flush=True)
        sys.exit(EXIT_NONFINITE)
