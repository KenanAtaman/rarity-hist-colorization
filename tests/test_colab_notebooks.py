"""The Run-all Colab notebooks must match what scripts/make_colab_notebooks.py builds from
run_experiment.ipynb (otherwise an edit to the main notebook did not reach them)."""
import importlib.util
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_colab_notebooks_up_to_date():
    spec = importlib.util.spec_from_file_location("mk", os.path.join(REPO, "scripts", "make_colab_notebooks.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    for tab in (1, 2):
        with open(os.path.join(REPO, "notebooks", f"colab_tab{tab}.ipynb")) as f:
            on_disk = json.load(f)
        assert on_disk == mk.build(tab), f"colab_tab{tab}.ipynb is stale: run python scripts/make_colab_notebooks.py"
