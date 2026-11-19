"""Collect results/*/metrics*.json into one table (Markdown + CSV) for the report.

    python -m eval.collect --results results [--tag places]
"""
import argparse
import csv
import glob
import json
import os

COLS = ["fid", "lpips", "psnr", "ssim", "hist_intersection", "colorfulness_gap",
        "colorfulness_pred", "colorfulness_gt", "rare_bin_recall", "rare_mass_ratio"]
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--tag", default="")
a = ap.parse_args()

fname = f"metrics{'_' + a.tag if a.tag else ''}.json"
rows = []
for p in sorted(glob.glob(os.path.join(a.results, "*", fname))):
    with open(p) as f:
        rows.append({"run": os.path.basename(os.path.dirname(p)), **json.load(f)})
with open(os.path.join(a.results, f"table{'_' + a.tag if a.tag else ''}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, ["run"] + COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print("| run | " + " | ".join(COLS) + " |"); print("|" + "---|" * (len(COLS) + 1))
for r in rows:
    print(f"| {r['run']} | " + " | ".join(f"{r.get(c, float('nan')):.4f}" for c in COLS) + " |")
