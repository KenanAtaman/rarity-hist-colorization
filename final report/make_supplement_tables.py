"""LaTeX tables generated from the result CSVs (no numbers typed by hand).

paired_main.tex is Table III of the report (inlined into main.tex); the other tables list every run and
every paired test for checking the numbers of the report.

Run from the repository root with the project venv, after paired_stats.py:

    .venv/bin/python "final report/paired_stats.py"
    .venv/bin/python "final report/make_supplement_tables.py"

Inputs:  results/drive/table.csv, results/drive/table_places.csv (eval.collect),
         final report/stats/{paired_seed,paired_image,stratified}.csv (paired_stats.py)
Outputs: final report/supp_tables/*.tex
"""
from __future__ import annotations

import csv
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "drive")
STATS = os.path.join(ROOT, "final report", "stats")
OUT = os.path.join(ROOT, "final report", "supp_tables")

# metric key -> (column header, decimals for values, decimals for differences)
METRICS = [("fid", r"FID$\downarrow$", 2, 2), ("lpips", r"LPIPS$\downarrow$", 3, 4),
           ("psnr", r"PSNR$\uparrow$", 2, 3), ("ssim", r"SSIM$\uparrow$", 3, 4),
           ("hist_intersection", r"HI$\uparrow$", 3, 4), ("colorfulness_gap", r"CG$\downarrow$", 2, 2),
           ("colorfulness_pred", r"$\bar C$", 1, 2), ("rare_bin_recall", r"RR$\uparrow$", 3, 4),
           ("rare_mass_ratio", "RM", 3, 3)]

GAN = r"$\lambda_{\mathrm{GAN}}{=}1$"
# Display name of every method (run-name prefix without the seed suffix).
NAMES = {
    "vanilla_e40": "(B1) Pix2Pix", "hist_global_unweighted_e40": "(B2) unweighted global hist.",
    "ddcolor_colorfulness_e40": "(B3) colorfulness loss", "hist_rarityoff_e40": "Ours, rarity off",
    "ours_e40": "Ours", "vanilla_e80": "(B1) Pix2Pix, 80 epochs", "ours_e80": "Ours, 80 epochs",
    "l1only_e40": "$L_1$-only", "l1only_hist_rarityoff_e40": r"$L_1$-only + $\mathcal{L}_{hist}$, rarity off",
    "l1only_hist_e40": r"$L_1$-only + $\mathcal{L}_{hist}$",
    "l1only_histglobal_e40": r"$L_1$-only + $\mathcal{L}_{hist}$, global only",
    "l1only_histgrid8_e40": r"$L_1$-only + $\mathcal{L}_{hist}$, grid $8{\times}8$",
    "l1only_histlh10_e40": r"$L_1$-only + $\mathcal{L}_{hist}$, $\lambda_h{=}10$",
    "ours_global_e40": "Ours, global term only", "ours_grid8_e40": r"Ours, grid $8{\times}8$",
    "ours_K16_e40": "Ours, $K{=}16$", "ours_K64_e40": "Ours, $K{=}64$",
    "ours_sigma0.5_e40": r"Ours, $\sigma{=}0.5$", "ours_sigma1.0_e40": r"Ours, $\sigma{=}1.0$",
    "ours_gamma0.1_e40": r"Ours, $\gamma{=}0.1$", "ours_gamma0.9_e40": r"Ours, $\gamma{=}0.9$",
    "ours_lh0.1_e40": r"Ours, $\lambda_h{=}0.1$", "ours_lh10_e40": r"Ours, $\lambda_h{=}10$",
    "zhang": "(B4) Zhang et al., mean decoding (released)",
    "zhang_annealed": "(B4) Zhang et al., annealed mean $T{=}0.38$ (paper)",
}
# Final study (40 / 80 epochs): blocks of (title, [run-name prefixes]); seeds are listed per run.
FINAL_BLOCKS = [
    ("With adversarial loss, 40 epochs",
     ["vanilla_e40", "hist_global_unweighted_e40", "ddcolor_colorfulness_e40", "hist_rarityoff_e40", "ours_e40"]),
    ("With adversarial loss, 80 epochs (training-length check)", ["vanilla_e80", "ours_e80"]),
    ("Without adversarial loss ($L_1$-only), 40 epochs",
     ["l1only_e40", "l1only_hist_rarityoff_e40", "l1only_hist_e40", "l1only_histglobal_e40",
      "l1only_histgrid8_e40", "l1only_histlh10_e40"]),
    ("Ablations with adversarial loss, 40 epochs, seed 0",
     ["ours_global_e40", "ours_grid8_e40", "ours_K16_e40", "ours_K64_e40", "ours_sigma0.5_e40",
      "ours_sigma1.0_e40", "ours_gamma0.1_e40", "ours_gamma0.9_e40", "ours_lh0.1_e40", "ours_lh10_e40"]),
    ("Pretrained external reference (ImageNet)", ["zhang", "zhang_annealed"]),
]
# Preliminary study (20 epochs, seed 0): run name -> display name.
PRELIM = [("vanilla_pix2pix", "(B1) Pix2Pix"), ("hist_global_unweighted", "(B2) unweighted global hist."),
          ("ddcolor_colorfulness", "(B3) colorfulness loss"), ("ours_full", "Ours (default)"),
          ("abl_rarity_off", "rarity off"), ("abl_global_only", "global term only"),
          ("abl_grid8", r"grid $8{\times}8$"), ("abl_K16", "$K{=}16$"), ("abl_K64", "$K{=}64$"),
          ("abl_sigma0.5", r"$\sigma{=}0.5$"), ("abl_sigma1.0", r"$\sigma{=}1.0$"),
          ("abl_gamma0.0", r"$\gamma{=}0$"), ("abl_gamma0.1", r"$\gamma{=}0.1$"), ("abl_gamma0.9", r"$\gamma{=}0.9$"),
          ("abl_lambda_h0.1", r"$\lambda_h{=}0.1$"), ("abl_lambda_h10", r"$\lambda_h{=}10$")]
COMPARISON_NAMES = {
    ("ours_e40", "vanilla_e40"): "Ours $-$ Pix2Pix",
    ("ours_e40", "hist_rarityoff_e40"): "Ours $-$ rarity off",
    ("hist_rarityoff_e40", "vanilla_e40"): "Rarity off $-$ Pix2Pix",
    ("ours_e40", "hist_global_unweighted_e40"): "Ours $-$ B2",
    ("ours_e40", "ddcolor_colorfulness_e40"): "Ours $-$ B3",
    ("l1only_hist_e40", "l1only_e40"): r"$L_1$+$\mathcal{L}_{hist}$ $-$ $L_1$-only",
    ("l1only_hist_e40", "l1only_hist_rarityoff_e40"): r"$L_1$+$\mathcal{L}_{hist}$ $-$ rarity off",
    ("l1only_hist_rarityoff_e40", "l1only_e40"): r"$L_1$+$\mathcal{L}_{hist}$ rarity off $-$ $L_1$-only",
}


def read(path: str) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


def table(name: str) -> dict:
    return {r["run"]: r for r in read(os.path.join(RES, name))}


def fmt(v, d: int, sign: bool = False) -> str:
    v = float(v)
    if math.isnan(v):
        return "--"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    if not sign and v < 1 and d >= 3:
        s = s.replace("0.", ".", 1)
    return s.replace("-", "$-$") if sign else s


def fmt_p(p: float) -> str:
    p = float(p)
    if p < 1e-3:
        return r"{<}.001"
    return f"{p:.3f}".lstrip("0")


def fmt_p_sci(p: float) -> str:
    """p-value for the image-level tests, which can be extremely small."""
    if p < 1e-15:
        return r"$<10^{-15}$"
    if p < 1e-3:
        e = math.floor(math.log10(p))
        return rf"${p / 10 ** e:.0f}{{\times}}10^{{{e}}}$"
    return f"{p:.3f}"


def runs_of(prefix: str, T: dict) -> list:
    seeded = [f"{prefix}_s{s}" for s in range(3) if f"{prefix}_s{s}" in T]
    return [(r, f"s{r[-1]}") for r in seeded] or [(prefix, "--")]


def write(name: str, text: str):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)


def per_run_table(T: dict) -> str:
    """Body rows: every run of the final study, one row per seed."""
    lines = []
    for title, prefixes in FINAL_BLOCKS:
        lines.append(r"\midrule" if lines else "")
        lines.append(rf"\multicolumn{{{len(METRICS) + 2}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for prefix in prefixes:
            for i, (run, seed) in enumerate(runs_of(prefix, T)):
                r = T[run]
                cells = [fmt(r[m], d) for m, _, d, _ in METRICS]
                name = NAMES[prefix] if i == 0 else ""          # method name only on its first seed row
                lines.append(f"{name} & {seed} & " + " & ".join(cells) + r" \\")
    return "\n".join(l for l in lines if l)


def header(first: str, cols: list, extra: str = "") -> str:
    return first + extra + " & " + " & ".join(cols) + r" \\"


def main():
    os.makedirs(OUT, exist_ok=True)
    T, TP = table("table.csv"), table("table_places.csv")
    cols = [h for _, h, _, _ in METRICS]
    spec = "@{}ll" + "c" * len(METRICS) + "@{}"

    for name, tab in [("per_run_coco.tex", T), ("per_run_places.tex", TP)]:
        write(name, "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                               header("Method", cols, " & Seed"), r"\midrule",
                               per_run_table(tab), r"\bottomrule", r"\end{tabular}", ""]))

    # Preliminary 20-epoch study: COCO metrics + Places FID / CG.
    spec_p = "@{}l" + "c" * (len(METRICS) + 2) + "@{}"
    rows = []
    for run, label in PRELIM:
        r, rp = T[run], TP[run]
        if run == "abl_gamma0.0":
            rows.append(label + rf" & \multicolumn{{{len(METRICS) + 2}}}{{c}}{{diverged at the first step (NaN loss; $\max w_k \approx 2{{\times}}10^9$)}} \\")
            continue
        cells = [fmt(r[m], d) for m, _, d, _ in METRICS] + [fmt(rp["fid"], 2), fmt(rp["colorfulness_gap"], 2)]
        rows.append(label + " & " + " & ".join(cells) + r" \\")
        if run == "ours_full":
            rows.append(r"\midrule")
    write("prelim_20ep.tex", "\n".join([rf"\begin{{tabular}}{{{spec_p}}}", r"\toprule",
                                        r" & \multicolumn{%d}{c}{COCO} & \multicolumn{2}{c}{Places365} \\" % len(METRICS),
                                        rf"\cmidrule(lr){{2-{len(METRICS) + 1}}}\cmidrule(l){{{len(METRICS) + 2}-{len(METRICS) + 3}}}",
                                        "Variant & " + " & ".join(cols) + r" & FID$\downarrow$ & CG$\downarrow$ \\",
                                        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Seed-level paired tests: "difference (p)"; dagger = same sign in all three seeds.
    seed = read(os.path.join(STATS, "paired_seed.csv"))
    for split, metrics, fname in [("coco", METRICS, "paired_seed_coco.tex"),
                                  ("places", [m for m in METRICS if m[0] in ("fid", "hist_intersection", "colorfulness_gap")],
                                   "paired_seed_places.tex")]:
        rows = []
        for (a, b), label in COMPARISON_NAMES.items():
            if (a, b) == ("l1only_hist_e40", "l1only_e40"):
                rows.append(r"\midrule")
            cells = []
            for m, _, _, dd in metrics:
                r = next(x for x in seed if x["A"] == a and x["B"] == b and x["split"] == split and x["metric"] == m)
                mark = r"$^\dagger$" if r["same_sign"] == "True" else ""
                cells.append(rf"\makecell{{{fmt(r['diff_mean'], dd, sign=True)}{mark}\\{{\tiny ({fmt_p(r['p_t'])})}}}}")
            rows.append(label + " & " + " & ".join(cells) + r" \\[2pt]")
        write(fname, "\n".join([rf"\begin{{tabular}}{{@{{}}l{'c' * len(metrics)}@{{}}}}", r"\toprule",
                                "Comparison (A $-$ B) & " + " & ".join(h for _, h, _, _ in metrics) + r" \\",
                                r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Compact version for the main report: one line per comparison, COCO and Places365 side by side.
    picked = [("coco", "fid", 2), ("coco", "hist_intersection", 3), ("coco", "colorfulness_gap", 2),
              ("places", "fid", 2), ("places", "colorfulness_gap", 2)]
    rows = []
    for (a, b), label in COMPARISON_NAMES.items():
        if (a, b) == ("l1only_hist_e40", "l1only_e40"):
            rows.append(r"\midrule")
        cells = []
        for split, m, dd in picked:
            r = next(x for x in seed if x["A"] == a and x["B"] == b and x["split"] == split and x["metric"] == m)
            mark = r"$^\dagger$" if r["same_sign"] == "True" else ""
            cells.append(rf"{fmt(r['diff_mean'], dd, sign=True)}{mark} {{\scriptsize (${fmt_p(r['p_t'])}$)}}")
        rows.append(label.replace(r"$L_1$+$\mathcal{L}_{hist}$ rarity off", "Rarity off").replace(r"\mathcal{L}_{hist}", r"\Lhist") + " & " + " & ".join(cells) + r" \\")
    write("paired_main.tex", "\n".join([r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
                                        r" & \multicolumn{3}{c}{COCO} & \multicolumn{2}{c}{Places365} \\",
                                        r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
                                        r"A $-$ B & FID$\downarrow$ & HI$\uparrow$ & CG$\downarrow$ & FID$\downarrow$ & CG$\downarrow$ \\",
                                        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Image-level Wilcoxon tests.
    img = read(os.path.join(STATS, "paired_image.csv"))
    rows = []
    for (a, b), label in COMPARISON_NAMES.items():
        if (a, b) == ("l1only_hist_e40", "l1only_e40"):
            rows.append(r"\midrule")
        cells = []
        for m, dd in [("colorfulness_gap", 2), ("hist_intersection", 4)]:
            r = next(x for x in img if x["A"] == a and x["B"] == b and x["metric"] == m)
            p, pmax = float(r["p_wilcoxon"]), float(r["p_wilcoxon_max_over_seeds"])
            cells += [fmt(r["diff_mean"], dd, sign=True), f"{100 * float(r['frac_A_better']):.1f}",
                      fmt_p_sci(p), fmt_p_sci(pmax)]
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    write("paired_image.tex", "\n".join([r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
                                         r" & \multicolumn{4}{c}{Colorfulness gap} & \multicolumn{4}{c}{Histogram intersection} \\",
                                         r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
                                         r"Comparison (A $-$ B) & diff. & A better (\%) & $p$ & max $p$/seed & diff. & A better (\%) & $p$ & max $p$/seed \\",
                                         r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))

    # Rarity-stratified statistics.
    st = read(os.path.join(STATS, "stratified.csv"))
    groups = list(dict.fromkeys(r["group"] for r in st))
    methods = list(dict.fromkeys(r["method"] for r in st))
    label = {"L1-only": "$L_1$-only", "L1-only + L_hist, rarity off": r"$L_1$-only + $\mathcal{L}_{hist}$, rarity off",
             "L1-only + L_hist": r"$L_1$-only + $\mathcal{L}_{hist}$", "Unweighted hist.": "(B2) unweighted hist.",
             "Colorfulness": "(B3) colorfulness", "Pix2Pix": "(B1) Pix2Pix", "Rarity off": "Ours, rarity off",
             "Zhang et al.": "(B4) Zhang et al. (annealed)"}
    rows = []
    for m in methods:
        rs = {r["group"]: r for r in st if r["method"] == m}
        cells = [fmt(rs[g]["ratio_mean"], 3) for g in groups] + [fmt(rs[g]["recall_mean"], 3) for g in groups]
        rows.append(label.get(m, m) + " & " + " & ".join(cells) + r" \\")
    gt = {g: next(r for r in st if r["group"] == g)["gt_share"] for g in groups}
    gnames = [g.replace("%", r"\%") for g in groups]
    write("stratified.tex", "\n".join([r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
                                       r" & \multicolumn{4}{c}{Predicted / GT pixel share} & \multicolumn{4}{c}{Recall} \\",
                                       r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
                                       "Method & " + " & ".join(gnames * 2) + r" \\",
                                       r"\emph{GT pixel share} & " + " & ".join(fmt(gt[g], 3) for g in groups) + r" & & & & \\",
                                       r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", ""]))
    print("written to", OUT)


if __name__ == "__main__":
    main()
