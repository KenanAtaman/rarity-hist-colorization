"""Run a list of experiments one after another: train, then evaluate (COCO, optionally Places).

    python scripts/run_queue.py --results_dir /content/drive/MyDrive/rarity_hist/results \\
        --priors_dir /content/drive/MyDrive/rarity_hist/artifacts --places \\
        configs/baseline_vanilla.yaml zhang configs/ablations/lambda_h10.yaml

Every step is skipped when its output already exists, so re-running the same command after a
stop (or a Colab disconnect) continues where it left off:
  - a missing prior (K / gamma ablations) is computed on the train split, saved in --priors_dir
    and linked into artifacts/;
  - training is skipped when log.csv already has the last epoch, otherwise it resumes from last.pt;
    a training process that crashes (data-loader crash, Drive hiccup, ...) is restarted up to
    TRAIN_RETRIES times, resuming from last.pt; a NaN / inf loss is never retried;
  - evaluation is skipped when metrics.json (metrics_places.json) exists;
  - the dataset-level ab statistics for the analysis figures (eval/ab_stats.py, COCO test set) are
    computed after the evaluation and skipped when ab_stats.npz exists.
"zhang" / "zhang_annealed" in the list evaluate the pretrained Zhang et al. model with the released
mean decoding / the paper's annealed-mean decoding (no training).

Stop button / Ctrl+C: the running training step saves last.pt (see src/train.py) and the queue
stops instead of moving on to the next run.

Several Colab tabs (--tab i --n_tabs n, all given the SAME list): tab i starts with every n-th item
(i, i+n, ...) and then continues with the rest in priority order, so a tab that finishes early
helps with the other tabs' items. A run being worked on is marked by results/<name>/RUNNING.json
(owner + time, refreshed every minute); other tabs skip it. A mark older than STALE_S (the tab
died or disconnected) is taken over, and training resumes from that run's last.pt.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402

PLACES_ARGS = ["--data_root", "data/places", "--test_list", "artifacts/splits/places_test.txt",
               "--tag", "places"]
ZHANG_ITEMS = ("zhang", "zhang_annealed")    # = eval.evaluate.ZHANG_MODELS (not imported: no torch here)


STALE_S = 15 * 60          # a RUNNING mark not refreshed for this long belongs to a dead tab
HEARTBEAT_S = 60
TRAIN_RETRIES = 2          # extra attempts after a crashed training process (each resumes from last.pt)
RETRY_WAIT_S = 60
EXIT_NONFINITE = 3         # = src.train.EXIT_NONFINITE (kept here so the queue does not import torch code)


class Stopped(Exception):
    pass


class Claim:
    """results/<name>/RUNNING.json: which tab works on a run, refreshed while it does."""

    def __init__(self, run_dir: str, owner: str):
        self.path, self.owner = os.path.join(run_dir, "RUNNING.json"), owner

    def _read(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def busy_elsewhere(self) -> bool:
        d = self._read()
        return bool(d) and d.get("owner") != self.owner and time.time() - d.get("time", 0) < STALE_S

    def refresh(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({"owner": self.owner, "time": time.time()}, f)
        os.replace(tmp, self.path)

    def release(self):
        d = self._read()
        if d and d.get("owner") == self.owner:
            os.remove(self.path)


_claim = None              # the Claim of the item being worked on (refreshed by run())


def run(cmd: list) -> int:
    """Run a command; on Ctrl+C / stop button let it finish its own save, then stop the queue."""
    print("\n>>> " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    try:
        while True:
            try:
                return proc.wait(timeout=HEARTBEAT_S)
            except subprocess.TimeoutExpired:
                if _claim is not None:
                    _claim.refresh()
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
    if os.path.islink(cfg.prior_path):                 # broken link left by an earlier session
        os.remove(cfg.prior_path)
    os.symlink(os.path.abspath(drive_copy), cfg.prior_path)


def evaluate(base: list, out_dir: str, places: bool):
    todo = [("metrics.json", [])] + ([("metrics_places.json", PLACES_ARGS)] if places else [])
    for fname, extra in todo:
        if os.path.exists(os.path.join(out_dir, fname)):
            print(f"skip: {out_dir}/{fname} exists", flush=True)
        elif run(base + extra) != 0:
            raise RuntimeError(f"evaluation failed: {' '.join(base + extra)}")


def ab_stats(name: str, a, py: str):
    """Dataset-level ab statistics of a finished run (eval/ab_stats.py), unless already saved."""
    if os.path.exists(os.path.join(a.results_dir, name, "ab_stats.npz")):
        print(f"skip: {name}/ab_stats.npz exists", flush=True)
    elif run([py, "-m", "eval.ab_stats", name, "--results_dir", a.results_dir,
              "--num_workers", a.num_workers]) != 0 or \
            not os.path.exists(os.path.join(a.results_dir, name, "ab_stats.npz")):
        raise RuntimeError(f"ab statistics failed for {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="config paths, or 'zhang' / 'zhang_annealed'")
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--priors_dir", required=True)
    ap.add_argument("--places", action="store_true", help="also evaluate on the Places365 subset")
    ap.add_argument("--num_workers", default="4")
    ap.add_argument("--tab", type=int, default=1, help="this tab's number, 1..n_tabs")
    ap.add_argument("--n_tabs", type=int, default=1)
    a = ap.parse_args()
    global _claim
    py = sys.executable
    order = a.runs[a.tab - 1::a.n_tabs]
    order += [r for r in a.runs if r not in order]
    # The owner is the tab number only: after a disconnect the same tab (new VM) takes its own
    # unfinished run back at once instead of waiting for the mark to go stale.
    owner = f"tab{a.tab}"
    busy, failed = [], []

    try:
        for i, item in enumerate(order, 1):
            print(f"\n======== [{i}/{len(order)}] {item} ========", flush=True)
            name = item if item in ZHANG_ITEMS else load_config(["--config", item]).name
            claim = Claim(os.path.join(a.results_dir, name), owner)
            if claim.busy_elsewhere():
                print(f"skip: another tab is working on {name}", flush=True)
                busy.append(name); continue
            claim.refresh(); _claim = claim
            try:
                work(item, a, py)
            except (RuntimeError, OSError) as e:       # one failing run must not block the rest
                print(f"!! {name} FAILED: {e}", flush=True)
                failed.append(name)
            finally:
                claim.release(); _claim = None
    except Stopped:
        print("\n!! queue stopped. Re-run the same cell to continue where it stopped.", flush=True)
        return
    print("\nqueue finished" + (f"; still running in another tab: {', '.join(busy)}" if busy else "")
          + (f"; FAILED (see the log above, re-run to retry): {', '.join(failed)}" if failed else ""),
          flush=True)


def work(item: str, a, py: str):
    """Prior (if missing) -> train (unless finished) -> evaluate -> ab statistics (unless done)."""
    if item in ZHANG_ITEMS:
        evaluate([py, "-m", "eval.evaluate", "--name", item, "--model", item,
                  "--results_dir", a.results_dir], os.path.join(a.results_dir, item), a.places)
        ab_stats(item, a, py)
        return
    cfg = load_config(["--config", item, "--results_dir", a.results_dir])
    if cfg.lambda_h > 0 and cfg.rarity:
        ensure_prior(item, cfg, a.priors_dir)
    if training_finished(cfg):
        print(f"skip training: {cfg.name} already has epoch {cfg.epochs - 1}", flush=True)
    else:
        cmd = [py, "-m", "src.train", "--config", item, "--results_dir", a.results_dir,
               "--num_workers", a.num_workers]
        for attempt in range(TRAIN_RETRIES + 1):
            code = run(cmd)
            if training_finished(cfg):
                break
            if code == EXIT_NONFINITE:
                raise RuntimeError(f"{cfg.name}: loss became NaN / inf (not retried)")
            if attempt < TRAIN_RETRIES:
                print(f"!! {cfg.name}: training exited with code {code} before epoch {cfg.epochs - 1}; "
                      f"retrying from last.pt in {RETRY_WAIT_S}s ({attempt + 1}/{TRAIN_RETRIES})", flush=True)
                time.sleep(RETRY_WAIT_S)
        else:
            raise RuntimeError(f"{cfg.name}: training did not reach epoch {cfg.epochs - 1}")
    evaluate([py, "-m", "eval.evaluate", "--config", item, "--results_dir", a.results_dir],
             os.path.join(a.results_dir, cfg.name), a.places)
    ab_stats(cfg.name, a, py)


if __name__ == "__main__":
    main()
