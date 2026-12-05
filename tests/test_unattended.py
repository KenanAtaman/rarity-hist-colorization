"""Behaviour needed for long unattended Colab runs (final 40-epoch study):
L1-only mode, NaN guard, crash retries in the queue, finite rarity weights, seed tables, configs."""
import glob
import importlib.util
import json
import math
import os
import types

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import Config, load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def tiny_cfg(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir()
    names = []
    for i in range(5):
        Image.fromarray(rng.integers(0, 255, (260, 270, 3), dtype=np.uint8)).save(tmp_path / "imgs" / f"{i}.jpg")
        names.append(f"imgs/{i}.jpg")
    (tmp_path / "train.txt").write_text("\n".join(names[:4]) + "\n")     # 4 images, batch 2 -> 2 batches/epoch
    (tmp_path / "val.txt").write_text(names[4] + "\n")
    return Config(name="unattended", results_dir=str(tmp_path / "results"), data_root=str(tmp_path),
                  train_list=str(tmp_path / "train.txt"), val_list=str(tmp_path / "val.txt"),
                  image_size=256, batch_size=2, num_workers=0, epochs=1, lambda_h=0.0,
                  device="cpu", n_samples=1, ckpt_minutes=0)


def test_l1_only_never_uses_the_discriminator(tiny_cfg):
    import csv

    import src.train as train
    tiny_cfg.lambda_gan = 0.0
    train.main(tiny_cfg)
    ck = torch.load(os.path.join(tiny_cfg.results_dir, "unattended", "last.pt"), map_location="cpu")
    assert ck["opt_D"]["state"] == {}                  # D's optimiser never took a step
    rows = list(csv.DictReader(open(os.path.join(tiny_cfg.results_dir, "unattended", "log.csv"))))
    assert float(rows[-1]["loss_D"]) == 0 and float(rows[-1]["gan"]) == 0 and float(rows[-1]["l1"]) > 0


def test_nan_loss_stops_without_overwriting_last_pt(tiny_cfg, monkeypatch):
    import src.train as train
    train.main(tiny_cfg)                               # one good epoch
    last = os.path.join(tiny_cfg.results_dir, "unattended", "last.pt")
    good = torch.load(last, map_location="cpu")

    real_loss = train.generator_loss

    def nan_loss(*args, **kw):
        total, terms = real_loss(*args, **kw)
        return total * float("nan"), terms

    monkeypatch.setattr(train, "generator_loss", nan_loss)
    tiny_cfg.epochs, tiny_cfg.ckpt_minutes = 2, 1e-9   # a mid-epoch save would happen right away
    with pytest.raises(train.NonFiniteLoss):
        train.main(tiny_cfg)
    after = torch.load(last, map_location="cpu")
    assert after["epoch"] == good["epoch"] == 0 and after["step"] == good["step"] == 2
    assert all(torch.equal(after["G"][k], good["G"][k]) for k in good["G"])


def test_save_atomic_retries_a_failed_write(tmp_path, monkeypatch):
    import src.train as train
    real_save, calls = torch.save, {"n": 0}

    def flaky_save(obj, path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("Transport endpoint is not connected")
        real_save(obj, path)

    monkeypatch.setattr(train.torch, "save", flaky_save)
    train.save_atomic({"x": 1}, str(tmp_path / "ck.pt"), wait_s=0)
    assert calls["n"] == 2 and torch.load(tmp_path / "ck.pt") == {"x": 1}


def test_non_finite_rarity_weights_are_rejected(tmp_path):
    from src.losses.hist_loss import build_hist_loss
    w = np.ones((8, 8)); w[0, 0] = np.inf                # what gamma = 0 gives on an empty bin
    np.savez(tmp_path / "prior.npz", w_k=w)
    cfg = Config(lambda_h=1.0, rarity=True, K=8, prior_path=str(tmp_path / "prior.npz"))
    with pytest.raises(ValueError, match="non-finite"):
        build_hist_loss(cfg)


def _queue_module():
    spec = importlib.util.spec_from_file_location("run_queue", os.path.join(REPO, "scripts", "run_queue.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("codes, finished_after, ok", [
    ([1, 0], 2, True),              # crash, then the retry resumes and finishes
    ([1, 1, 1], None, False),       # crashes every time: give up after TRAIN_RETRIES
    ([3], None, False),             # NaN: never retried
])
def test_queue_retries_crashed_training(monkeypatch, codes, finished_after, ok):
    q = _queue_module()
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        return codes[len(calls) - 1]

    monkeypatch.setattr(q, "run", fake_run)
    monkeypatch.setattr(q, "training_finished", lambda cfg: finished_after is not None and len(calls) >= finished_after)
    monkeypatch.setattr(q, "evaluate", lambda *a, **k: None)
    monkeypatch.setattr(q, "ab_stats", lambda *a, **k: None)
    monkeypatch.setattr(q, "RETRY_WAIT_S", 0)
    a = types.SimpleNamespace(results_dir="unused", priors_dir="unused", num_workers="0", places=False)
    if ok:
        q.work(os.path.join(REPO, "configs/final/vanilla_e40_s0.yaml"), a, "python")
    else:
        with pytest.raises(RuntimeError):
            q.work(os.path.join(REPO, "configs/final/vanilla_e40_s0.yaml"), a, "python")
    assert len(calls) == len(codes)


def test_seed_table(tmp_path):
    import subprocess
    import sys
    for run, fid in [("vanilla_e40_s0", 14.0), ("vanilla_e40_s1", 16.0), ("zhang", 30.0)]:
        (tmp_path / run).mkdir()
        (tmp_path / run / "metrics.json").write_text(json.dumps({"fid": fid}))
    r = subprocess.run([sys.executable, "-m", "eval.collect", "--results", str(tmp_path)],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import csv
    rows = list(csv.DictReader(open(tmp_path / "table_seeds.csv")))
    assert len(rows) == 1 and rows[0]["group"] == "vanilla_e40" and rows[0]["n_seeds"] == "2"
    assert float(rows[0]["fid"]) == 15.0 and math.isclose(float(rows[0]["fid_std"]), math.sqrt(2))


def test_final_configs_are_consistent():
    paths = sorted(glob.glob(os.path.join(REPO, "configs", "final", "*.yaml")))
    assert len(paths) == 32
    ablations = sorted(glob.glob(os.path.join(REPO, "configs", "ablations_e40", "*.yaml")))
    assert len(ablations) == 10                              # proposal ablations at the final setting
    paths += ablations
    names = set()
    for p in paths:
        cfg = load_config(["--config", p])
        assert cfg.name == os.path.basename(p)[:-5], p      # folder name = file name
        assert cfg.epochs in (40, 80) and f"_e{cfg.epochs}_s{cfg.seed}" in cfg.name + "_", p
        names.add(cfg.name)
    assert len(names) == len(paths)
