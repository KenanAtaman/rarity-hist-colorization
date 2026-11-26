"""The Run-all Colab notebook must match what scripts/make_colab_notebooks.py builds from
run_experiment.ipynb (otherwise an edit to the main notebook did not reach it)."""
import importlib.util
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_colab_notebook_up_to_date():
    spec = importlib.util.spec_from_file_location("mk", os.path.join(REPO, "scripts", "make_colab_notebooks.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    with open(os.path.join(REPO, "notebooks", "colab_run_all.ipynb")) as f:
        on_disk = json.load(f)
    assert on_disk == mk.build(), "colab_run_all.ipynb is stale: run python scripts/make_colab_notebooks.py"
