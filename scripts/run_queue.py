"""Run a list of experiments one after another: train, then evaluate (COCO, optionally Places).

    python scripts/run_queue.py --results_dir /content/drive/MyDrive/rarity_hist/results \\
        --priors_dir /content/drive/MyDrive/rarity_hist/artifacts --places \\
        configs/baseline_vanilla.yaml zhang configs/ablations/lambda_h10.yaml

Every step is skipped when its output already exists, so re-running the same command after a
stop (or a Colab disconnect) continues where it left off:
  - a missing prior (K / gamma ablations) is computed on the train split, saved in --priors_dir
    and linked into artifacts/;
  - training is skipped when log.csv already has the last epoch, otherwise it resumes from last.pt;
  - evaluation is skipped when metrics.json (metrics_places.json) exists.
"zhang" in the list evaluates the pretrained Zhang et al. model (no training).

Stop button / Ctrl+C: the running training step saves last.pt (see src/train.py) and the queue
stops instead of moving on to the next run.
"""
from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402

PLACES_ARGS = ["--data_root", "data/places", "--test_list", "artifacts/splits/places_test.txt",
               "--tag", "places"]


class Stopped(Exception):
    pass


def run(cmd: list) -> int:
    """Run a command; on Ctrl+C / stop button let it finish its own save, then stop the queue."""
    print("\n>>> " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # further presses must not kill the save
        proc.send_signal(signal.SIGINT)                   # harmless if the child already got it
        proc.wait()
        raise Stopped


def training_finished(cfg) -> bool:
    path = os.path.join(cfg.results_dir, cfg.name, "log.csv")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return bool(rows) and int(rows[-1]["epoch"]) >= cfg.epochs - 1


def ensure_prior(config: str, cfg, priors_dir: str):
    if os.path.exists(cfg.prior_path):
        return
    drive_copy = os.path.join(priors_dir, os.path.basename(cfg.prior_path))
    if not os.path.exists(drive_copy):
        os.makedirs(priors_dir, exist_ok=True)
        if run([sys.executable, "-m", "src.prior.compute_prior", "--config", config,
                "--prior_path", drive_copy, "--num_workers", "4"]) != 0:
            raise RuntimeError(f"prior computation failed for {config}")
    os.makedirs(os.path.dirname(cfg.prior_path) or ".", exist_ok=True)
    os.symlink(os.path.abspath(drive_copy), cfg.prior_path)


def evaluate(base: list, out_dir: str, places: bool):
    todo = [("metrics.json", [])] + ([("metrics_places.json", PLACES_ARGS)] if places else [])
    for fname, extra in todo:
        if os.path.exists(os.path.join(out_dir, fname)):
            print(f"skip: {out_dir}/{fname} exists", flush=True)
        elif run(base + extra) != 0:
            raise RuntimeError(f"evaluation failed: {' '.join(base + extra)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="config paths, or 'zhang'")
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--priors_dir", required=True)
    ap.add_argument("--places", action="store_true", help="also evaluate on the Places365 subset")
    ap.add_argument("--num_workers", default="4")
    a = ap.parse_args()
    py = sys.executable

    try:
        for i, item in enumerate(a.runs, 1):
            print(f"\n======== [{i}/{len(a.runs)}] {item} ========", flush=True)
            if item == "zhang":
                evaluate([py, "-m", "eval.evaluate", "--name", "zhang", "--model", "zhang",
                          "--results_dir", a.results_dir], os.path.join(a.results_dir, "zhang"), a.places)
                continue
            cfg = load_config(["--config", item, "--results_dir", a.results_dir])
            if cfg.lambda_h > 0 and cfg.rarity:
                ensure_prior(item, cfg, a.priors_dir)
            if training_finished(cfg):
                print(f"skip training: {cfg.name} already has epoch {cfg.epochs - 1}", flush=True)
            else:
                run([py, "-m", "src.train", "--config", item, "--results_dir", a.results_dir,
                     "--num_workers", a.num_workers])
                if not training_finished(cfg):         # stopped, or crashed before the last epoch
                    raise RuntimeError(f"{cfg.name}: training did not reach epoch {cfg.epochs - 1}; "
                                       "re-run the queue to resume")
            evaluate([py, "-m", "eval.evaluate", "--config", item, "--results_dir", a.results_dir],
                     os.path.join(a.results_dir, cfg.name), a.places)
    except Stopped:
        print("\n!! queue stopped. Re-run the same cell to continue where it stopped.", flush=True)
        return
    print("\nqueue finished", flush=True)


if __name__ == "__main__":
    main()
