# rarity-hist-colorization

A differentiable, rarity-weighted multi-scale histogram loss for Pix2Pix GAN grayscale
colorization in CIELAB space, to counter desaturation. The generator (U-Net) and the
discriminator (70x70 PatchGAN) are unchanged, so inference cost is identical to Pix2Pix.

    L = L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist
    L_hist = D_w(h, h_hat) + (beta / P) * sum_p D_w(h^(p), h_hat^(p))      (global + P patches)
    D_w    = 1/2 * sum_k w_k (sqrt(h_k + eps) - sqrt(h_hat_k + eps))^2     (weighted squared Hellinger)

Team members: see [`docs/TEAM_GUIDE.md`](docs/TEAM_GUIDE.md) for the project summary, status, task list and step-by-step Colab instructions.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | One flat config; every ablation is a flag (`rarity`, `multiscale`, `grid`, `K`, `sigma`, `gamma`, `lambda_h`, ...) |
| `src/data/` | sRGB <-> CIELAB (differentiable), COCO dataset |
| `src/prior/` | Empirical `ab` prior, rarity weights `w_k`, offline script (train split only) |
| `src/losses/` | Soft histogram, weighted Hellinger, `L_hist`, colorfulness loss |
| `src/models/` | U-Net generator, PatchGAN discriminator (Pix2Pix architecture) |
| `src/baselines/zhang.py` | Pretrained Zhang et al. (ECCV 2016) |
| `src/train.py` | Training loop (resumable) |
| `eval/` | FID, LPIPS, PSNR, SSIM, histogram intersection, colorfulness gap, rare-bin recall |
| `configs/` | 4 baseline/main configs + `ablations/` (20-epoch study) + `final/` (40-epoch study: seeds, L1-only) |
| `notebooks/run_experiment.ipynb` | Thin Colab runner |
| `tests/` | Unit tests for losses (gradients, NaN-safety, normalization), metrics and an end-to-end smoke test |

## Quick start (local CPU, tests only)

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest -q

## Full pipeline (Colab Pro, see the notebook)

    bash scripts/download_coco.sh data/coco
    python scripts/make_splits.py --coco_root data/coco        # 24k train / 1k val / 5k test (val2017)
    python -m src.prior.compute_prior                           # once, TRAIN split only
    python -m src.train --config configs/ours_full.yaml         # any flag can be overridden, e.g. --grid 8
    python -m eval.evaluate --config configs/ours_full.yaml
    python -m eval.evaluate --name zhang --model zhang          # baseline (4)
    python -m eval.collect --results results                    # table for the report

| Experiment | Config |
|---|---|
| Vanilla Pix2Pix | `configs/baseline_vanilla.yaml` |
| + unweighted global histogram loss | `configs/baseline_hist_global_unweighted.yaml` |
| + DDColor colorfulness loss | `configs/baseline_colorfulness.yaml` |
| Ours (rarity-weighted, multi-scale 4x4) | `configs/ours_full.yaml` |
| Ablations (rarity, global vs multi-scale, 8x8, K, sigma, gamma, lambda_h) | `configs/ablations/*.yaml` |
| Final study, 40 epochs: vanilla / ours (3 seeds), L1-only with and without L_hist (no discriminator, `lambda_gan: 0`), other baselines; vanilla / ours at 80 epochs as a training-length check | `configs/final/*.yaml` |

## Notes
- The rarity prior is computed once on the training split only and never on val/test.
- Rare-bin recall: rare set = least frequent observed training bins holding at most 5% of the
  training color mass; recall = fraction of ground-truth pixels in that set that the prediction also
  places in it (`eval/metrics/image_metrics.py`).
- Pix2Pix architecture follows the official implementation (junyanz/pytorch-CycleGAN-and-pix2pix, BSD).
  The Zhang et al. network follows richzhang/colorization (MIT).
