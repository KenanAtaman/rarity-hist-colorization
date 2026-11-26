"""Stopping a run in the middle of an epoch must save last.pt, and re-running must resume there."""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import Config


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
    return Config(name="resume", results_dir=str(tmp_path / "results"), data_root=str(tmp_path),
                  train_list=str(tmp_path / "train.txt"), val_list=str(tmp_path / "val.txt"),
                  image_size=256, batch_size=2, num_workers=0, epochs=2, lambda_h=0.0,
                  device="cpu", n_samples=1, ckpt_minutes=0)


def test_stop_mid_epoch_then_resume(tiny_cfg, monkeypatch):
    import src.train as train

    real_loss, calls = train.generator_loss, {"n": 0}

    def stop_on_second_batch(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt          # what the Colab stop button sends
        return real_loss(*args, **kw)

    monkeypatch.setattr(train, "generator_loss", stop_on_second_batch)
    train.main(tiny_cfg)                     # must return normally, not crash
    last = os.path.join(tiny_cfg.results_dir, "resume", "last.pt")
    ck = torch.load(last, map_location="cpu")
    assert ck["partial"] == (0, 1) and ck["epoch"] == -1 and ck["step"] == 1
    assert not os.path.exists(last + ".tmp")

    monkeypatch.setattr(train, "generator_loss", real_loss)
    tiny_cfg.ckpt_minutes = 1e-9             # also exercise the periodic mid-epoch save
    train.main(tiny_cfg)                     # 1 remaining batch of epoch 0, then 2 batches of epoch 1
    ck = torch.load(last, map_location="cpu")
    assert ck["partial"] is None and ck["epoch"] == 1 and ck["step"] == 4


def test_old_checkpoint_without_partial_key_still_resumes(tiny_cfg):
    import src.train as train

    tiny_cfg.epochs = 1
    train.main(tiny_cfg)
    last = os.path.join(tiny_cfg.results_dir, "resume", "last.pt")
    ck = torch.load(last, map_location="cpu"); ck.pop("partial"); torch.save(ck, last)   # pre-change format
    tiny_cfg.epochs = 2
    train.main(tiny_cfg)
    assert torch.load(last, map_location="cpu")["epoch"] == 1
