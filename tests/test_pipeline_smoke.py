"""End-to-end CPU smoke test on synthetic images: splits -> prior -> train (2 steps) -> evaluate.
Catches wiring bugs before spending Colab hours. FID needs >= 2 images per set; we use 4."""
import numpy as np
import pytest
from PIL import Image

from src.config import Config


@pytest.fixture
def tiny_data(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir()
    names = []
    for i in range(6):
        arr = rng.integers(0, 255, (300, 320, 3), dtype=np.uint8)
        Image.fromarray(arr).save(tmp_path / "imgs" / f"{i}.jpg"); names.append(f"imgs/{i}.jpg")
    for split, sel in [("train", names[:4]), ("val", names[4:5]), ("test", names)]:
        (tmp_path / f"{split}.txt").write_text("\n".join(sel) + "\n")
    return tmp_path


def test_prior_train_eval(tiny_data):
    from eval.evaluate import evaluate, load_generator
    from src.prior.compute_prior import compute_prior
    from src.train import main

    d = tiny_data
    cfg = Config(name="smoke", results_dir=str(d / "results"), data_root=str(d),
                 train_list=str(d / "train.txt"), val_list=str(d / "val.txt"),
                 test_list=str(d / "test.txt"), batch_size=2, num_workers=0, epochs=1,
                 max_steps=2, K=8, grid=2, lambda_h=1.0, lambda_colorful=0.1,
                 prior_path=str(d / "prior.npz"), device="cpu", n_samples=2)
    p, p_tilde, w = compute_prior(cfg, size=64)
    assert abs(p.sum().item() - 1) < 1e-6 and abs((p_tilde * w).sum().item() - 1) < 1e-6
    np.savez(cfg.prior_path, p=p.numpy(), p_tilde=p_tilde.numpy(), w_k=w.numpy())

    main(cfg)
    assert (d / "results" / "smoke" / "last.pt").exists()
    main(cfg)                                                   # resume path must not crash
    G = load_generator(cfg, "last", "ours", "cpu")
    res = evaluate(cfg, G, "cpu", cfg.test_list, batch_size=3, eval_prior=cfg.prior_path, eval_K=cfg.K)
    for k in ["fid", "lpips", "psnr", "ssim", "hist_intersection", "colorfulness_gap", "rare_bin_recall"]:
        assert np.isfinite(res[k]), k
