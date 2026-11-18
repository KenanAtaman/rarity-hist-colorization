# Project: Rarity-Weighted Histogram Loss for GAN Colorization (CS485/585)

## Overview
We address desaturation in Pix2Pix (U-Net + 70x70 PatchGAN) grayscale colorization in CIELAB space by adding a differentiable, rarity-weighted multi-scale histogram loss (`L_hist`) without changing generator architecture or inference cost.

## Core Math & Implementation Rules
- **Color Space:** Input is `L`, generator predicts `ab = G(L)`.
- **Soft Histogram:** Separable 1D Gaussian kernels to form a `K x K` (default `K=32`) soft `ab` histogram, normalized to sum to 1. Must be fully vectorized across batch and `1 + P` scales (no Python loops over pixels or patches).
- **Rarity Weights:** Precomputed ONCE on MS-COCO training split only (`p_tilde`), saved to disk, never computed on test/val splits.
- **Loss:** Weighted squared Hellinger distance with `eps = 1e-8` inside `sqrt` to prevent NaN gradients on empty bins.
- **Total Objective:** `L = L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist` (global + `P` local patches, default `4x4` grid).

## Baselines & Ablations to Support
- Baselines: (1) Vanilla Pix2Pix, (2) Pix2Pix + unweighted global histogram loss, (3) Pix2Pix + DDColor colorfulness loss, (4) Zhang et al. pretrained.
- Config flags needed for ablations: rarity weighting on/off, global vs multi-scale, grid size (`4x4` vs `8x8`), `K`, `sigma`, `gamma`, `lambda_h`.

## Evaluation Metrics
FID, LPIPS, PSNR, SSIM, histogram intersection, colorfulness gap to ground truth, and recall of rarest `ab` bins.

## Engineering Rules
- Framework: PyTorch. Target training environment: Google Colab Pro (GPU).
- Always write unit tests for loss functions: verify differentiability (non-zero, finite gradients, no NaNs on empty bins) and shape/normalization invariants before running training.
- Keep code modular, clean, and well-commented so all 4 group members can read and explain it.
