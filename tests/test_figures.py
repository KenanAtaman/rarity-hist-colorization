"""Smoke tests for the report figures and the Places list script, on synthetic data."""
import subprocess
import sys

import numpy as np
from PIL import Image

from eval.figures import curves, prior_figure
from src.config import Config


def test_prior_and_curves(tmp_path):
    K = 8
    p = np.random.default_rng(0).random((K, K)); p /= p.sum()
    np.savez(tmp_path / "prior.npz", p_tilde=p, w_k=1 / (p + 0.01))
    prior_figure(str(tmp_path / "prior.npz"), str(tmp_path / "prior.png"))
    run = tmp_path / "r1"; run.mkdir()
    (run / "log.csv").write_text("epoch,step,loss_D,loss_G,gan,l1,hist,col,val_l1,time_s\n"
                                 "0,10,0.7,5,0.8,0.2,0,0,0.19,3\n1,20,0.7,4,0.8,0.15,0,0,0.14,3\n")
    curves(Config(results_dir=str(tmp_path)), [("r1", "run")], str(tmp_path / "c.png"))
    assert (tmp_path / "prior.png").exists() and (tmp_path / "c.png").exists()


def test_make_places_list(tmp_path):
    d = tmp_path / "places" / "val_256"; d.mkdir(parents=True)
    for i in range(10):
        Image.new("RGB", (8, 8)).save(d / f"Places365_val_{i:08d}.jpg")
    out = tmp_path / "list.txt"
    subprocess.run([sys.executable, "scripts/make_places_list.py", "--places_dir", str(d),
                    "--data_root", str(tmp_path / "places"), "--out", str(out), "--n", "4"], check=True)
    lines = out.read_text().split()
    assert len(lines) == 4 and lines[0].startswith("val_256/")
