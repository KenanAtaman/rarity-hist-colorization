import numpy as np
import pytest

from src.config import Config, load_config
from src.losses.hist_loss import build_hist_loss


def test_lambda_zero_disables_loss():
    assert build_hist_loss(Config(lambda_h=0.0)) is None


def test_rarity_off_needs_no_prior():
    crit = build_hist_loss(Config(lambda_h=1.0, rarity=False))
    assert crit.w is None


def test_rarity_on_loads_prior_and_checks_K(tmp_path):
    p = tmp_path / "prior.npz"
    np.savez(p, p_tilde=np.full((8, 8), 1 / 64), w_k=np.ones((8, 8)))
    assert build_hist_loss(Config(lambda_h=1.0, K=8, prior_path=str(p))).w.shape == (8, 8)
    with pytest.raises(ValueError):
        build_hist_loss(Config(lambda_h=1.0, K=16, prior_path=str(p)))


@pytest.mark.parametrize("f", ["baseline_vanilla", "baseline_hist_global_unweighted",
                               "baseline_colorfulness", "ours_full", "base"])
def test_all_yaml_configs_load(f):
    load_config(["--config", f"configs/{f}.yaml"])


def test_all_ablation_configs_load():
    import glob
    files = glob.glob("configs/ablations/*.yaml")
    assert len(files) >= 10
    for f in files:
        load_config(["--config", f])
