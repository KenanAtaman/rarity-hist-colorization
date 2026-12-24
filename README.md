# A Rarity-Weighted Histogram Loss Against Desaturation in GAN Colorization

CS485/585 (Deep Generative Networks, Bilkent University) term project, Group 12:
Ahmet Kenan Ataman, Afşin Sıddık Atçeken, Göktuğ Mert Boyar.

Grayscale colorization models trained with regression losses produce dull, desaturated colors. We add a
differentiable, **rarity-weighted, multi-scale histogram loss** `L_hist` to the Pix2Pix colorization
baseline (U-Net generator + 70x70 PatchGAN) in CIELAB space. The architecture and the inference cost
do not change.

    L      = L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist
    L_hist = D_w(h, h_hat) + (beta / P) * sum_p D_w(h^(p), h_hat^(p))      (global + 4x4 patches)
    D_w    = 1/2 * sum_k w_k (sqrt(h_k + eps) - sqrt(h_hat_k + eps))^2     (weighted squared Hellinger)

`h`, `h_hat` are soft 32x32 `ab` histograms of the ground truth and the prediction (separable Gaussian
kernels, one batched matrix product for all patches). `w_k` are rarity weights computed once on the
training split: `w_k ∝ ((1 - gamma) p_tilde_k + gamma / K^2)^-1`.

**Report:** [`final report/main.pdf`](final%20report/main.pdf) (8 pages).

## Main results

COCO val2017 (5k test images), 256x256, 40 epochs, mean ± std over 3 seeds. CG = colorfulness gap to
the ground truth, C̄ = mean colorfulness (ground truth 41.9), RR / RM = recall / mass ratio of the
rarest 5% of training colors. "Rarity off" = our loss with `w_k = 1`.

| Method | FID ↓ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | HI ↑ | CG ↓ | C̄ | RR ↑ | RM |
|---|---|---|---|---|---|---|---|---|---|
| (B1) Pix2Pix | 13.13±0.27 | .197 | 21.66 | .876 | .416 | 17.71±0.18 | 39.0 | .143 | .867 |
| (B2) + unweighted global hist. | 12.96±0.29 | .198 | 21.61 | .876 | .417 | 17.61±0.08 | 39.9 | .150 | .924 |
| (B3) + colorfulness loss (DDColor) | 12.99±0.10 | .199 | 21.54 | .874 | .414 | 17.72±0.18 | 40.5 | .152 | .934 |
| Ours, rarity off | 13.26±0.17 | .199 | 21.59 | .876 | .419 | 17.73±0.42 | 39.7 | .141 | .884 |
| **Ours** | 13.08±0.14 | .197 | 21.65 | .876 | **.421** | **17.24±0.16** | 39.3 | .141 | .850 |
| L1-only (no GAN) | 19.67±0.35 | .166 | 23.96 | .925 | .357 | 24.40±0.42 | 19.5 | .001 | .001 |
| L1-only + L_hist, rarity off | 20.21±0.46 | .164 | 23.92 | .924 | .379 | 23.37±0.40 | 20.8 | .002 | .005 |
| L1-only + L_hist | 19.48±0.43 | .164 | 23.90 | .918 | .374 | 23.18±0.40 | 21.0 | .010 | .030 |
| (B4) Zhang et al. (pretrained, annealed mean) | 29.27 | .179 | 22.06 | .908 | .396 | 14.27 | 42.3 | .141 | .481 |

Findings:
- **No quality cost.** FID, LPIPS, PSNR and SSIM of our model equal those of Pix2Pix (seed-paired
  p ≥ 0.79).
- **Small, consistent color gain with the GAN.** Colorfulness gap −0.47 and histogram intersection
  +0.006 in every seed (paired t-test p = 0.003 / 0.02), better on 54–56% of the test images
  (Wilcoxon p < 1e-11). On Places365 (out of domain) only the colorfulness gap improves in every seed.
- **What the rarity weights do.** With the GAN, a colorfulness-gap gain is seen on average only with them (`w_k = 1`
  gives none on average; weights on vs. off: −0.49 in every seed, p = 0.08; the weights also make the loss value about
  1.9x larger, so part of this may be loss strength), while about half of the small histogram
  intersection gain is there without them. Without the adversarial loss, unweighted matching costs
  FID, while the weights move mass into the rarest colors (rare mass 0.005 → 0.030) and improve FID (Places365 −1.8, p = 0.002).
- **Pix2Pix is only mildly desaturated** at this scale (93% of the ground-truth colorfulness, every
  rarity group within 15% of the right share), which limits what a desaturation loss can add; with
  strong desaturation (L1-only) the loss improves every color metric in every seed.

## Repository layout

| Path | Content |
|---|---|
| `src/config.py` | One flat config; every ablation is a flag (`rarity`, `multiscale`, `grid`, `K`, `sigma`, `gamma`, `lambda_h`, `lambda_gan`, ...) |
| `src/data/` | Differentiable sRGB ↔ CIELAB conversion, COCO / Places image-list dataset |
| `src/prior/` | Empirical `ab` prior and rarity weights (refuses any split but train) |
| `src/losses/` | Soft histogram, weighted Hellinger, `L_hist`, colorfulness loss (B3) |
| `src/models/` | U-Net generator and PatchGAN discriminator (Pix2Pix architecture) |
| `src/baselines/zhang.py` | Pretrained Zhang et al. (ECCV 2016), mean and annealed-mean decoding |
| `src/train.py` | Resumable training loop (stop-safe checkpoints, NaN guard) |
| `eval/` | Metrics, evaluation, result tables (`collect.py`), dataset-level `ab` statistics (`ab_stats.py`), figures |
| `configs/` | `final/` (40-epoch study, 3 seeds, L1-only, rarity off, 80-epoch check), `ablations_e40/` (40-epoch ablations), `ablations/` + top-level files (preliminary 20-epoch study) |
| `scripts/` | COCO download, splits, Places list, resumable experiment queue (`run_queue.py`) |
| `notebooks/` | `run_experiment.ipynb` (Colab runner) and the generated single-tab `colab_run_all.ipynb` |
| `tests/` | Unit tests: histogram normalization and gradients (finite, non-zero, no NaN on empty bins), batched vs. reference loop, color conversion, prior, metrics, resume, queue, smoke test |
| `artifacts/prior_K32_g0.5.npz` | The default training-split prior and rarity weights |
| `final report/` | LaTeX source and PDF of the report, figure / statistics / table scripts |

## Setup and tests

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest -q

The tests run on CPU in about a minute and need no data.

## Reproducing the experiments

All training was done on Google Colab Pro (one GPU; A100 ≈ 60–85 s per epoch).

    bash scripts/download_coco.sh data/coco
    python scripts/make_splits.py --coco_root data/coco       # 24k train / 1k val / 5k test (= val2017)
    python scripts/make_places_list.py --places_dir data/places/val_256 --data_root data/places   # 1k Places365 images (OOD)
    python -m src.prior.compute_prior                          # once, TRAIN split only
    python -m src.train --config configs/final/ours_e40_s0.yaml
    python -m eval.evaluate --config configs/final/ours_e40_s0.yaml
    python -m eval.evaluate --name zhang_annealed --model zhang_annealed
    python -m eval.evaluate --config configs/final/ours_e40_s0.yaml --data_root data/places \
        --test_list artifacts/splits/places_test.txt --tag places
    python -m eval.ab_stats ours_e40_s0                        # per-image and per-bin statistics
    python -m eval.collect --results results                   # table.csv, table_seeds.csv
    python -m eval.collect --results results --tag places      # table_places.csv, table_seeds_places.csv

`scripts/run_queue.py` (used by `notebooks/colab_run_all.ipynb`) runs a whole list of configs:
train → evaluate on COCO and Places365 → `ab_stats`, skipping finished steps and resuming interrupted
runs from `last.pt`.

| Experiment | Configs |
|---|---|
| B1 Pix2Pix / B2 unweighted global hist. / B3 colorfulness / ours, seeds 0–2 | `configs/final/{vanilla,hist_global_unweighted,ddcolor_colorfulness,ours}_e40_s*.yaml` |
| Rarity off (`w_k = 1`), with and without GAN | `configs/final/hist_rarityoff_e40_s*.yaml`, `configs/final/l1only_hist_rarityoff_e40_s*.yaml` |
| L1-only (`lambda_gan: 0`) with / without `L_hist` | `configs/final/l1only_e40_s*.yaml`, `configs/final/l1only_hist_e40_s*.yaml` |
| L1-only components (global only, 8x8 grid, `lambda_h = 10`) | `configs/final/l1only_hist{global,grid8,lh10}_e40_s*.yaml` |
| Ablations: global, 8x8, K, sigma, gamma, lambda_h | `configs/ablations_e40/*.yaml` |
| 80-epoch training-length check | `configs/final/{vanilla,ours}_e80_s0.yaml` |
| Preliminary 20-epoch study | `configs/{baseline_*,ours_full}.yaml`, `configs/ablations/*.yaml` |

### Report figures, statistics and tables

The evaluated runs are in `results/drive/` (`metrics*.json`, `log.csv`, `config.yaml` and `ab_stats.npz`
of every run, plus the `table*.csv` summaries). The image grid used by the teaser and qualitative figures and the Zhang et al. column are in
`results/drive/figures/`. Checkpoints are not included. From the included files:

    .venv/bin/python "final report/paired_stats.py"            # seed-level t-tests, per-image Wilcoxon, stratified stats
    .venv/bin/python "final report/make_figures.py"            # figures of the report
    .venv/bin/python "final report/make_tables.py"             # LaTeX tables from the result CSVs (Table III of the report)
    cd "final report" && latexmk -pdf main.tex

## Notes

- The rarity prior is computed once on the training split and never on validation or test data.
  Evaluation always uses `K = 32` and the default prior, so runs with other `K` / `gamma` are scored on
  the same bins.
- Rare-bin recall: the rare set holds the least frequent observed training bins that together contain
  5% of the training pixels; recall is the share of ground-truth pixels in that set whose prediction is
  also in it (`eval/metrics/image_metrics.py`).
- The Pix2Pix architecture follows the official implementation (junyanz/pytorch-CycleGAN-and-pix2pix,
  BSD license); the Zhang et al. network and weights follow richzhang/colorization (MIT license).
