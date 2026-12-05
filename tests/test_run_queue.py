"""scripts/run_queue.py on synthetic images (CPU): computes a missing prior, trains, evaluates,
and on a second call skips everything that is already done."""
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def tiny_cfg(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir()
    names = []
    for i in range(6):
        arr = rng.integers(0, 255, (300, 320, 3), dtype=np.uint8)
        Image.fromarray(arr).save(tmp_path / "imgs" / f"{i}.jpg"); names.append(f"imgs/{i}.jpg")
    for split, sel in [("train", names[:4]), ("val", names[4:5]), ("test", names)]:
        (tmp_path / f"{split}.txt").write_text("\n".join(sel) + "\n")
    cfg = dict(name="queue_smoke", data_root=str(tmp_path), train_list=str(tmp_path / "train.txt"),
               val_list=str(tmp_path / "val.txt"), test_list=str(tmp_path / "test.txt"),
               batch_size=2, epochs=1, max_steps=2, K=8, grid=2, lambda_h=1.0, rarity=True,
               prior_path=str(tmp_path / "artifacts" / "prior_K8.npz"), device="cpu", n_samples=2)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return tmp_path, path


def _queue(tmp_path, cfg_path):
    cmd = [sys.executable, "scripts/run_queue.py", str(cfg_path), "--results_dir", str(tmp_path / "results"),
           "--priors_dir", str(tmp_path / "drive_priors"), "--num_workers", "0"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_queue_runs_then_skips(tiny_cfg):
    tmp_path, cfg_path = tiny_cfg
    out1 = _queue(tmp_path, cfg_path)
    run_dir = tmp_path / "results" / "queue_smoke"
    assert (tmp_path / "drive_priors" / "prior_K8.npz").exists()          # prior saved on "Drive"
    assert os.path.islink(tmp_path / "artifacts" / "prior_K8.npz")       # and linked for training
    assert (run_dir / "last.pt").exists() and (run_dir / "metrics.json").exists()
    assert (run_dir / "ab_stats.npz").exists()                            # analysis statistics too
    assert "queue finished" in out1 and "FAILED" not in out1

    out2 = _queue(tmp_path, cfg_path)
    assert "skip training" in out2 and "metrics.json exists" in out2
    assert "src.train" not in out2 and "eval.evaluate" not in out2 and "eval.ab_stats" not in out2


def _load_queue_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_queue", os.path.join(REPO, "scripts", "run_queue.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_claim_fresh_stale_and_own(tmp_path):
    import json
    import time
    q = _load_queue_module()
    mine, other = q.Claim(str(tmp_path / "run"), "tab1"), q.Claim(str(tmp_path / "run"), "tab2")
    assert not mine.busy_elsewhere()                     # no mark yet
    other.refresh()
    assert mine.busy_elsewhere() and not other.busy_elsewhere()
    mine.release()                                       # must not remove someone else's mark
    assert (tmp_path / "run" / "RUNNING.json").exists()
    (tmp_path / "run" / "RUNNING.json").write_text(json.dumps({"owner": "tab2", "time": time.time() - q.STALE_S - 1}))
    assert not mine.busy_elsewhere()                     # stale: the other tab died
    mine.refresh(); mine.release()
    assert not (tmp_path / "run" / "RUNNING.json").exists()


def test_queue_skips_run_owned_by_other_tab(tiny_cfg):
    import json
    import time
    tmp_path, cfg_path = tiny_cfg
    run_dir = tmp_path / "results" / "queue_smoke"
    run_dir.mkdir(parents=True)
    (run_dir / "RUNNING.json").write_text(json.dumps({"owner": "tab2", "time": time.time()}))
    out = _queue(tmp_path, cfg_path)                     # runs as tab 1
    assert "another tab is working on queue_smoke" in out and "still running in another tab" in out
    assert not (run_dir / "last.pt").exists()
