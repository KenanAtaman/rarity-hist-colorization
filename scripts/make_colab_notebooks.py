"""Build the "Run all" Colab notebooks from notebooks/run_experiment.ipynb.

    python scripts/make_colab_notebooks.py

Writes notebooks/colab_tab1.ipynb and notebooks/colab_tab2.ipynb: setup, unit tests, data,
prior, the run queue (Section 4) preset for two parallel tabs, figures and the results table.
The one-off and manual cells (sanity run, single run, separate evaluation) are left out, so
"Runtime -> Run all" does the whole experiment list without any edits. Re-run this script
after changing run_experiment.ipynb.
"""
import copy
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "notebooks", "run_experiment.ipynb")

# Sections of run_experiment.ipynb (by their markdown heading) that are NOT in the Run-all notebooks.
DROP = ("## 3b.", "### 4b.", "## 5.", "### Baseline (4)", "### Out-of-domain test")


def _lines(s):
    parts = s.split("\n")
    return [x + "\n" for x in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def build(tab: int, n_tabs: int = 2) -> dict:
    nb = json.load(open(SRC))
    cells, skip = [], False
    for c in nb["cells"]:
        text = "".join(c["source"])
        if c["cell_type"] == "markdown" and text.startswith("#"):
            skip = text.startswith(DROP)
        if not skip:
            cells.append(copy.deepcopy(c))

    title = (f"# Colab runner, tab {tab} of {n_tabs}: Runtime -> Run all\n"
             "Generated from `run_experiment.ipynb` by `scripts/make_colab_notebooks.py`; edit that notebook, "
             "not this one.\n\n"
             f"Runs every experiment of the project in priority order. Open `colab_tab{3 - tab}.ipynb` in a second "
             "tab to finish in about half the time (each tab skips runs the other one is working on).\n\n"
             "1. Runtime -> Change runtime type -> **L4 GPU**.\n"
             "2. Runtime -> **Run all**. Allow the Drive access; paste the GitHub token if asked.\n"
             "3. Keep the tab open. After a disconnect or a stop: **Run all** again, it continues where it stopped.")
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": _lines(title)}

    for c in cells:
        text = "".join(c["source"])
        if "N_TABS, TAB = 1, 1" in text:
            c["source"] = _lines(text.replace("N_TABS, TAB = 1, 1", f"N_TABS, TAB = {n_tabs}, {tab}"))
    assert any(f"N_TABS, TAB = {n_tabs}, {tab}" in "".join(c["source"]) for c in cells), "queue cell not found"

    nb["cells"] = cells
    nb["metadata"].setdefault("colab", {})["gpuType"] = "L4"
    nb["metadata"]["colab"]["name"] = f"colab_tab{tab}.ipynb"
    return nb


if __name__ == "__main__":
    for tab in (1, 2):
        out = os.path.join(REPO, "notebooks", f"colab_tab{tab}.ipynb")
        with open(out, "w") as f:
            json.dump(build(tab), f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("wrote", out)
