"""Tests for eval/ab_stats.py: the dataset-level ab statistics used by the report's analysis figures."""
import os

import numpy as np
import torch

from eval.ab_stats import batch_stats, group_stats, rarity_groups
from eval.metrics import RareBinRecall, hist_intersection

PRIOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "artifacts", "prior_K32_g0.5.npz")


def _colourful(B=3, H=48, W=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, 3, H, W, generator=g)


def test_batch_stats_counts_every_pixel_and_perfect_prediction_is_diagonal():
    gt = _colourful()
    conf, cp, cg, hi = batch_stats(gt, gt, K=32)
    assert conf.sum().item() == gt.shape[0] * gt.shape[2] * gt.shape[3]
    m = conf.view(32 * 32, 32 * 32)
    assert m.sum().item() == m.diagonal().sum().item()        # prediction == GT -> only diagonal
    assert torch.allclose(cp, cg) and torch.allclose(hi, torch.ones_like(hi), atol=1e-5)


def test_batch_stats_matches_existing_metrics():
    gt, pred = _colourful(seed=1), _colourful(seed=2)
    _, _, _, hi = batch_stats(pred, gt, K=32)
    assert torch.allclose(hi, hist_intersection(pred, gt, 32))


def test_rarity_groups_partition_observed_bins():
    p = np.load(PRIOR)["p"]
    grp = rarity_groups(p)
    flat = p.flatten()
    assert (grp[flat == 0] == -1).all() and (grp[flat > 0] >= 0).all()
    assert flat[grp == 0].sum() <= 0.05 + 1e-9                  # group 0 = the 5% rare set
    # groups are ordered by rarity: every bin of group g is at most as frequent as any bin of g+1
    for g in range(grp.max()):
        assert flat[grp == g].max() <= flat[grp == g + 1].min()


def test_group0_reproduces_rare_bin_recall(tmp_path):
    """Recall / mass ratio of rarity group 0 computed from the confusion counts must equal the
    RareBinRecall metric of eval/evaluate.py on the same images (same prior, same bins)."""
    gt, pred = _colourful(B=4, seed=3), _colourful(B=4, seed=4)
    pred = 0.5 * pred + 0.5 * gt                                 # partly correct prediction
    conf, *_ = batch_stats(pred, gt, K=32)
    r = RareBinRecall(PRIOR); r.update(pred, gt); ref = r.compute()
    s = group_stats(conf.view(1024, 1024).numpy(), rarity_groups(np.load(PRIOR)["p"]))
    assert np.isclose(s["recall"][0], ref["rare_bin_recall"])
    assert np.isclose(s["pred_share"][0] / s["gt_share"][0], ref["rare_mass_ratio"])
    assert s["gt_share"].sum() <= 1.0 + 1e-9                     # out-of-prior GT bins are not in any group


def test_cli_writes_npz_and_skips_existing(tmp_path):
    """End to end on synthetic images: tiny trained model -> ab_stats.npz; a second call skips it,
    and a run without a checkpoint is reported as failed instead of stopping the loop."""
    from PIL import Image

    from eval.ab_stats import main
    from src.config import Config
    from src.train import main as train_main

    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir()
    names = []
    for i in range(4):
        Image.fromarray(rng.integers(0, 255, (280, 300, 3), dtype=np.uint8)).save(tmp_path / "imgs" / f"{i}.jpg")
        names.append(f"imgs/{i}.jpg")
    for split in ("train", "val", "test"):
        (tmp_path / f"{split}.txt").write_text("\n".join(names) + "\n")
    res = tmp_path / "results"
    cfg = Config(name="tiny", results_dir=str(res), data_root=str(tmp_path),
                 train_list=str(tmp_path / "train.txt"), val_list=str(tmp_path / "val.txt"),
                 test_list=str(tmp_path / "test.txt"), batch_size=2, num_workers=0, epochs=1,
                 max_steps=1, lambda_h=0.0, device="cpu", n_samples=2)
    train_main(cfg)
    (res / "broken").mkdir()

    failed = main(["tiny", "broken", "--results_dir", str(res), "--test_list", str(tmp_path / "test.txt"),
                   "--num_workers", "0"])
    assert failed == ["broken"]
    d = np.load(res / "tiny" / "ab_stats.npz")
    assert d["conf"].shape == (1024, 1024) and d["conf"].sum() == 4 * 256 * 256
    assert d["hi"].shape == d["cf_pred"].shape == d["cf_gt"].shape == (4,)
    mtime = os.path.getmtime(res / "tiny" / "ab_stats.npz")
    main(["tiny", "--results_dir", str(res), "--test_list", str(tmp_path / "test.txt"), "--num_workers", "0"])
    assert os.path.getmtime(res / "tiny" / "ab_stats.npz") == mtime     # skipped, not recomputed
