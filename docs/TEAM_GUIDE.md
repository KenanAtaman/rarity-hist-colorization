# Team Guide: Project Summary, Status and How to Run the Experiments

This guide explains what the project is about, what has been done, what is left, who runs which
experiment, and the exact steps to run an experiment on Colab.

## 1. What the project is about

**Problem.** GAN-based colorization models such as Pix2Pix tend to produce dull, brownish images.
When the model is uncertain, the "safest" prediction is an average color close to gray/brown, so
rare, saturated colors (bright red, purple, ...) are almost never produced.

**Our idea.** Keep the Pix2Pix architecture unchanged and add one loss term, `L_hist`, during training.

- **Color space: CIELAB.** `L` is lightness, `ab` are the two color channels. The generator receives
  `L` and predicts `ab = G(L)`.
- **Soft histogram.** We build a 32x32 histogram of the `ab` colors of the predicted and the
  ground-truth image. Gaussian kernels make it differentiable, so gradients can flow through it.
- **Rarity weights.** We count once, on the COCO training split only, how often each color bin
  appears (the "prior"). Rare colors get a high weight, so missing a rare color costs more.
- **Distance.** Weighted squared Hellinger distance between the two histograms.
- **Multi-scale.** The histogram is compared for the whole image and for each cell of a 4x4 grid, so
  the colors also have to land in the right regions.
- **Total objective:** `L = L_cGAN + lambda_1 * L_L1 + lambda_h * L_hist`

Only training changes, so the inference cost is the same as plain Pix2Pix.

**Methods we compare**

1. Vanilla Pix2Pix
2. Pix2Pix + unweighted global histogram loss
3. Pix2Pix + DDColor colorfulness loss
4. Zhang et al. (pretrained, no training)
5. Ours: rarity-weighted, multi-scale histogram loss

**Metrics:** FID, LPIPS, PSNR, SSIM, histogram intersection, colorfulness gap to ground truth,
recall of the rarest `ab` bins. Test sets: COCO val2017 (5,000 images) and a Places365
out-of-domain subset (1,000 images).

## 2. What has been done

- The full pipeline is in this repository:

  | Path | Content |
  |---|---|
  | `src/losses/` | Soft histogram, Hellinger distance, `L_hist`, colorfulness loss |
  | `src/prior/` | Color prior and rarity weights |
  | `src/models/` | Pix2Pix U-Net generator and 70x70 PatchGAN discriminator |
  | `src/train.py` | Training loop; resumes automatically if Colab disconnects |
  | `eval/` | All metrics and the report figures |
  | `src/baselines/zhang.py` | Zhang et al. baseline |
  | `configs/` | One config file per experiment (main runs and ablations) |
  | `notebooks/run_experiment.ipynb` | Colab notebook that runs everything |

- 53 unit tests pass locally and on Colab (A100).
- Two issues found on Colab were fixed (missing data modules, corrupted COCO download).

## 3. What is left and the timeline

| Dates | Work |
|---|---|
| Nov 20-21 | Data, prior, 1-epoch sanity run (A). Meanwhile B and C do the one-time setup (Section 5.1) |
| Nov 22-26 | Main experiments in parallel, then evaluation |
| Nov 26-30 | Ablation experiments, figures |
| Nov 30 - Dec 2 | Progress presentation |

## 4. Who runs what

| Member | Tasks |
|---|---|
| **A** | Prior computation and sanity run; fixing the epoch count and `lambda_h`. Trains `ours_full.yaml`. Evaluates Zhang et al. Runs the `K` / `gamma` ablations (they need their own prior files). Collects the results, makes the figures, coordinates the report and the presentation |
| **B** | `baseline_vanilla.yaml`, then `baseline_hist_global_unweighted.yaml`. Ablations: `ablations/rarity_off_multiscale.yaml`, `ablations/rarity_on_global.yaml` |
| **C** | `baseline_colorfulness.yaml`. Ablations: `ablations/grid8.yaml`, `ablations/lambda_h0.1.yaml`, `ablations/lambda_h10.yaml`; if time allows `ablations/sigma0.5.yaml`, `ablations/sigma1.0.yaml` |

Everyone evaluates the models they trained (COCO and Places).

## 5. Step by step (B and C)

### 5.1 One-time setup (can be done right now)

1. Accept the GitHub invitation (the repository is private).
2. Create a token: GitHub -> Settings -> Developer settings -> Personal access tokens ->
   **Tokens (classic)** -> Generate new token. Tick `repo`, set the expiry to the end of December.
   Do not use a fine-grained token: it cannot access a private repository owned by another user.
3. Download `notebooks/run_experiment.ipynb` from GitHub and open it in Colab
   (File -> Upload notebook). Colab saves a copy to your Drive.
4. Runtime -> Change runtime type -> GPU (A100 if available, otherwise L4).
5. Left sidebar, key icon (Secrets): add `GITHUB_TOKEN` with your token and turn on
   "Notebook access" (per notebook: an uploaded copy needs it turned on again). If Secrets
   time out or are unavailable, the clone cell asks you to paste the token instead.
6. Run in order:
   - **Section 0**: mounts Drive, clones the repo. It must print a GPU name.
   - **Section 1**: unit tests. All must pass. If not, stop and post the output to the group.
   - **Section 2**: downloads COCO (about 20 GB, takes a while). At the end it must print
     `train: 24000`, `val: 1000`, `test: 5000`.
7. **Do not run Section 3.** The prior is computed once by A and committed to the repository;
   everyone must use the same file.

### 5.2 Training (after A announces that the prior and the epoch count are in the repository)

1. In a new session run Sections 0, 1 and 2 again.
   - Section 0 pulls the latest code automatically.
   - Section 2 now loads COCO from the Drive cache (a few minutes).
   - Skip Section 3 again.
2. In Section 4 change only these two lines, then run the cell:
   ```python
   CONFIG = 'configs/baseline_vanilla.yaml'   # the config assigned to you
   EXTRA = ''                                 # keep it empty
   ```
3. Keep the browser tab open while training. If the runtime disconnects, run Sections 0, 1, 2 and
   4 again with the same `CONFIG`; training resumes from `last.pt`. Re-running Section 4 after a run
   has finished is harmless (it detects that all epochs are done).
   You can stop at any time: `last.pt` is saved every 10 minutes and when you press the stop
   button (■). Wait for the `!! stopped: saved last.pt ...` line before disconnecting.
4. After training, look at the sample image cell. Columns: grayscale | prediction | ground truth.

### 5.3 Evaluation (after each training run)

1. In Section 5, with the same `CONFIG`, run:
   - the "Evaluate" cell (COCO test, 5,000 images),
   - the "Out-of-domain test" cell (Places, 1,000 images).
2. Skip the "Zhang" cell; A runs it.
3. Do not run Sections 6 and 7; A runs them once all results are collected.

### 5.4 Sharing the results

1. Every run creates a folder under `MyDrive/rarity_hist/results/`, named after the run
   (for example `vanilla_pix2pix`, `abl_grid8`).
2. Share that folder with A (Viewer access is enough).
3. Post a short note to the group: config, GPU type, total training time, any errors or NaN.

### 5.5 Rules

- Do not change any code or config file. Only change the `CONFIG` line in the notebook.
- Do not change batch size, seed, epochs or any other setting. All runs must use identical settings,
  otherwise the results are not comparable.
- If you see an error, NaN or "out of memory", do not try to fix it by changing settings. Stop and
  post a screenshot to the group.
- Colab Pro gives about 100 compute units per month. Approximate cost: A100 about 12 units/hour,
  L4 about 5 units/hour. A will say which GPU to use once the sanity run shows the epoch time.
- The local Colab disk is wiped after each session; this is expected. Everything that must persist
  (checkpoints, results) is stored on Drive.
