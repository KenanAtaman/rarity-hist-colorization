"""Collect results/*/metrics*.json into one table (Markdown + CSV) for the report.

    python -m eval.collect --results results [--tag places]

Writes table[_tag].csv with one row per run. Runs named <group>_s<seed> (e.g. vanilla_e40_s0,
vanilla_e40_s1, ...) are also summarised per group as mean and sample std over the seeds, in
table_seeds[_tag].csv: this is the table to compare methods on, because it shows how much a
metric moves between seeds alone.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

COLS = ["fid", "lpips", "psnr", "ssim", "hist_intersection", "colorfulness_gap",
        "colorfulness_pred", "colorfulness_gt", "rare_bin_recall", "rare_mass_ratio"]
SEED_RE = re.compile(r"^(.*)_s(\d+)$")


def seed_groups(rows):
    """{group: [rows]} for runs named <group>_s<seed>, in order of first appearance."""
    groups = {}
    for r in rows:
        m = SEED_RE.match(r["run"])
        if m:
            groups.setdefault(m.group(1), []).append(r)
    return groups


def mean_std(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else float("nan")
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""

    rows = []
    for p in sorted(glob.glob(os.path.join(a.results, "*", f"metrics{suffix}.json"))):
        with open(p) as f:
            rows.append({"run": os.path.basename(os.path.dirname(p)), **json.load(f)})
    with open(os.path.join(a.results, f"table{suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["run"] + COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("| run | " + " | ".join(COLS) + " |"); print("|" + "---|" * (len(COLS) + 1))
    for r in rows:
        print(f"| {r['run']} | " + " | ".join(f"{r.get(c, float('nan')):.4f}" for c in COLS) + " |")

    groups = seed_groups(rows)
    if not groups:
        return
    print("\nPer group over seeds: mean ± std (n = number of seeds)")
    print("| group | n | " + " | ".join(COLS) + " |"); print("|" + "---|" * (len(COLS) + 2))
    out = []
    for g, rs in groups.items():
        row = {"group": g, "n_seeds": len(rs)}
        cells = []
        for c in COLS:
            m, s = mean_std([r.get(c, float("nan")) for r in rs])
            row[c], row[c + "_std"] = m, s
            cells.append(f"{m:.4f} ± {s:.4f}")
        out.append(row)
        print(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
    with open(os.path.join(a.results, f"table_seeds{suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["group", "n_seeds"] + [x for c in COLS for x in (c, c + "_std")])
        w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
