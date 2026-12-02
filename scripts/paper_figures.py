"""Earlier versions of the degree-heterogeneity and empirical figures.

The manuscript's F4 and F6 are drawn by scripts/synthetic_analyze.py and
scripts/figure_empirical.py.

Both are drawn from tables that are already committed under docs/, so no run
is needed. Each figure is written as a PDF without caption for the manuscript
and as a PNG preview that carries the caption (conventions, N, realizations).
scripts/final_analyze.py calls draw_all() after F1 to F3.

F4 reads docs/axis3/contrast.csv and partB.csv (scripts/axis3_analyze.py) and
docs/sym_nullspace/axis3_subset_N996.csv (scripts/sym_nullspace_check.py).
F5 reads docs/realdata_scan/crossorder_scan.csv, docs/realdata_null/
null_samples.csv and perm_samples.csv, and the science-gallery files in
docs/realdata_inspect (scripts/realdata_*.py).

    python scripts/paper_figures.py
    python scripts/paper_figures.py --docs docs --figs figures/final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hosync.empirical import SYM_LAM1_RATIO_MAX
from hosync.observables import S_GRID
from hosync.plotting import (
    INK,
    INK2,
    MARKERS,
    SERIES,
    SURFACE,
    new_figure,
    panel_label,
    save_manuscript_and_preview,
    style_axis,
)

FAMILIES = ("hom", "uni2", "poi", "nb0.5", "nb1.0", "nb1.0 indep")
FAMILY_LABELS = {
    "hom": "hom.",
    "uni2": "unif.",
    "poi": "Pois.",
    "nb0.5": "NB\n0.5",
    "nb1.0": "NB\n1.0",
    "nb1.0 indep": "NB 1.0\nindep.",
}
SMALL = {"fontsize": 6.5, "frameon": False, "handlelength": 1.4, "labelspacing": 0.25}
TRIALS = (
    ("weighted_cells_v23", "two modes per layer, cut by cell"),
    ("weighted_cells", "Fiedler vectors, cut by cell"),
    ("louvain_joint", "Louvain overlap indicators"),
    ("fiedler_pair", "Fiedler vectors"),
    ("louvain_pairwise", "pairwise Louvain indicators"),
    ("sign_cells", "sign-cell indicators"),
)
NULLS = (
    ("triadic", "triadic\nrewired"),
    ("both", "both\nrewired"),
    ("binned", "relabel\n(bins)"),
    ("free", "relabel\n(free)"),
)


def heterogeneity_tables(docs: Path, n: int = 2004, k2: int = 12) -> dict:
    """The three tables behind F4, restricted to what the panels show."""
    con = pd.read_csv(docs / "axis3" / "contrast.csv")
    con = con[(con["k2_target"] == k2) & con["variant"].isin(["sumB_mean", "sumB_sym"])]
    part_b = pd.read_csv(docs / "axis3" / "partB.csv")
    sym = pd.read_csv(docs / "sym_nullspace" / "axis3_subset_N996.csv")
    sym = sym.assign(one_minus_c2=1.0 - sym["ground_cos_sym"] ** 2)
    return {"contrast": con, "partB": part_b[part_b["N"] == n], "sym": sym, "N": n, "k2": k2}


def figure_f4(docs: Path, figs: Path) -> dict:
    """F4: peripheral Fiedler pairs, the misalignment curve, and the ground-state ratio."""
    tab = heterogeneity_tables(docs)
    con, part_b, sym, n, k2 = (tab[k] for k in ("contrast", "partB", "sym", "N", "k2"))
    x = np.arange(len(FAMILIES))
    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)

    ax = axes[0]
    for var, marker, color, label in (
        ("sumB_mean", "o", SERIES[1], "mean"),
        ("sumB_sym", "s", SERIES[0], r"$L_{\mathrm{sym}}$"),
    ):
        for size, face in ((2004, color), (996, "white")):
            g = con[(con["variant"] == var) & (con["N"] == size)].set_index("cond")
            y = g.loc[list(FAMILIES), "frac_peripheral_all"].to_numpy(float)
            ax.plot(x, y, "-", marker=marker, ms=3.4, lw=0.7, color=color, mfc=face)
        ax.plot([], [], marker=marker, ls="-", lw=0.7, ms=3.4, color=color, label=label)
    ax.set_xticks(x, [FAMILY_LABELS[f] for f in FAMILIES], fontsize=6.0)
    ax.set_ylim(-0.04, 1.0)
    ax.set_ylabel("fraction with peripheral Fiedler pair", fontsize=8)
    ax.legend(loc="upper left", **SMALL)
    panel_label(ax, "(a)")

    ax = axes[1]
    for i, fam in enumerate(FAMILIES):
        g = part_b[part_b["cond"] == fam].sort_values("p_swap")
        c, m = SERIES[i % 6], MARKERS[i % 6]
        ax.plot(
            g["p_swap"], g["R_max_sumB_mean"], "--", marker=m, ms=3.0, lw=0.7, color=c, mfc="white"
        )
        if "indep" not in fam:
            ax.plot(g["p_swap"], g["R_max_sumB_sym"], "-", marker=m, ms=3.0, lw=0.7, color=c)
        ax.plot(
            [],
            [],
            "-",
            marker=m,
            ms=3.0,
            lw=0.7,
            color=c,
            label=FAMILY_LABELS[fam].replace("\n", " "),
        )
    ax.set_ylim(-0.2, 5.6)
    ax.set_xlabel(r"exchanged fraction $p$", fontsize=8)
    ax.set_ylabel(r"$\max_s R$", fontsize=8)
    ax.legend(loc="upper left", **{**SMALL, "fontsize": 6.0})
    panel_label(ax, "(b)")

    ax = axes[2]
    ax.axhline(SYM_LAM1_RATIO_MAX, color=INK2, lw=0.8, ls="--")
    for i, fam in enumerate(FAMILIES):
        label = "nb1.0 indep" if "indep" in fam else f"{fam} comono"
        g = sym[sym["cond_label"] == label]
        g = g[g["one_minus_c2"] > 1e-9]
        if len(g):
            ax.plot(
                g["one_minus_c2"],
                g["lam1_over_lam2_max_sumB_sym"],
                MARKERS[i % 6],
                ms=2.6,
                color=SERIES[i % 6],
                mfc="white" if "indep" in fam else SERIES[i % 6],
                mew=0.6,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$1-c^2$", fontsize=8)
    ax.set_ylabel(r"$\max_s\lambda_1/\lambda_2$ of $L_{\mathrm{sym}}$", fontsize=8)
    panel_label(ax, "(c)")

    reps_b = int(part_b["reps"].max())
    reps_a = int(pd.read_csv(docs / "axis3" / "alpha_c.csv")["reps"].max())
    per_fam = int(sym.groupby("cond_label").size().max())
    save_manuscript_and_preview(
        fig,
        figs / "F4_heterogeneity",
        "Degree heterogeneity: homogeneous, uniform, Poisson and negative-binomial (dispersion "
        "0.5 and 1.0) degrees with rank-matched layers, and negative binomial 1.0 with "
        "independent layer degrees; mean k1 = 10 with 90% of pairwise stubs in-block, minimum "
        f"degree 3. (a) Fraction of instances on the shared partition at mean k2 = {k2} (21 "
        f"values of alpha from 0 to 0.98, {reps_a} realizations each) whose Fiedler pair is "
        "peripheral (participation number below 10 nodes or degree mass below 0.5): budget sumB "
        "with normalization mean (A = L1 / mean k1, B = L2 / mean k2; circles) and with the "
        "degree-normalized layers of L_sym (squares); filled N = 2004, open N = 996. (b) max_s R "
        f"against the exchanged fraction p at alpha = 0.9, mean k2 = {k2}, N = {n}, {reps_b} "
        "realizations: budget sumB with normalization mean (dashed, open) and with L_sym (solid, "
        "filled); L_sym is omitted for independent degrees, which fail the ground-state "
        "criterion. (c) max_s lambda1 / lambda2 of L_sym(s) (budget sumB) against 1 - c^2, c the "
        f"overlap of the two layers' ground states, one point per instance at N = 996, {per_fam} "
        "per family (shared partition at alpha = 0, 0.3, 0.5, 0.98 for mean k2 = 6 and 12, and "
        "the misaligned partitions of panel b, 2 realizations each); open: independent degrees; "
        f"dashed line: the cut {SYM_LAM1_RATIO_MAX:g}; the homogeneous family has c = 1 and lies "
        "off the axes. max_s over s = 0.1, ..., 0.9.",
    )
    return tab


def empirical_tables(docs: Path) -> dict:
    """Curves, null samples, sign table and Ritz bounds behind F5."""
    scan = pd.read_csv(docs / "realdata_scan" / "crossorder_scan.csv")
    scan = scan[(scan["weighting"] == "unweighted") & (scan["min_k2"] == 3)].set_index("dataset")
    curves = {}
    for name in ("science-gallery", "contact-high-school"):
        row = scan.loc[name]
        curves[name] = {
            "N": int(row["n_nodes"]),
            "R": np.array([row[f"R_s{s:.2f}"] for s in S_GRID], dtype=float),
            "zeta": np.array([row[f"zeta_s{s:.2f}"] for s in S_GRID], dtype=float),
        }
    null = pd.read_csv(docs / "realdata_null" / "null_samples.csv")
    perm = pd.read_csv(docs / "realdata_null" / "perm_samples.csv")
    cols = ["mode", "zeta_max_sumB_mean", "zeta_max_sumB_diag", "R_max_sumB_mean"]
    parts = [
        d[(d["dataset"] == "science-gallery") & (d["min_k2"] == 3)][cols] for d in (null, perm)
    ]
    samples = pd.concat(parts, ignore_index=True)
    inspect = docs / "realdata_inspect"
    sign = json.loads((inspect / "science-gallery_k2ge3.json").read_text())["sign_table_mean_norm"]
    bound = json.loads((inspect / "science-gallery_k2ge3_cell_bound.json").read_text())
    return {"curves": curves, "samples": samples, "sign": sign, "bound": bound}


def figure_f5(docs: Path, figs: Path) -> dict:
    """F5: science-gallery against the high-school control, the nulls, cells and Ritz bounds."""
    tab = empirical_tables(docs)
    curves, samples, sign, bound = (tab[k] for k in ("curves", "samples", "sign", "bound"))
    exact = bound["exact"]
    fig, grid = plt.subplots(2, 3, figsize=(7.0, 4.7))
    fig.patch.set_facecolor(SURFACE)
    for ax in grid.ravel():
        style_axis(ax)
    s = np.asarray(S_GRID)
    names = (("science-gallery", "science gallery", SERIES[1], "o"),)
    names += (("contact-high-school", "high school", SERIES[0], "s"),)

    for ax, key, ylabel, tag in (
        (grid[0, 0], "R", r"$R(s)$", "(a)"),
        (grid[0, 1], "zeta", r"$\zeta(s)$", "(b)"),
    ):
        for name, label, color, marker in names:
            ax.plot(
                s, curves[name][key], "-", marker=marker, ms=3.0, lw=0.8, color=color, label=label
            )
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel(r"triadic weight $s$", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        panel_label(ax, tag)
    grid[0, 1].legend(loc="lower left", **SMALL)

    ax = grid[0, 2]
    counts = np.array([[sign["A+B+"], sign["A+B-"]], [sign["A-B+"], sign["A-B-"]]], dtype=float)
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=1.6 * counts.max(), aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(counts[i, j])}", ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1], [r"$v_B>0$", r"$v_B<0$"], fontsize=7)
    ax.set_yticks([0, 1], [r"$v_A>0$", r"$v_A<0$"], fontsize=7)
    ax.grid(False)
    ax.tick_params(length=0)
    panel_label(ax, "(c)")

    x = np.arange(len(NULLS))
    ax = grid[1, 0]
    for off, col, color, label in (
        (-0.2, "zeta_max_sumB_mean", SERIES[1], "mean"),
        (0.2, "zeta_max_sumB_diag", SERIES[0], "diag"),
    ):
        data = [samples[samples["mode"] == m][col].to_numpy(float) for m, _ in NULLS]
        box = ax.boxplot(
            data,
            positions=x + off,
            widths=0.32,
            whis=(0, 100),
            patch_artist=True,
            manage_ticks=False,
        )
        for patch in box["boxes"]:
            patch.set(facecolor="white", edgecolor=color, linewidth=0.8)
        for part in ("whiskers", "caps", "medians"):
            for line in box[part]:
                line.set(color=color, linewidth=0.8)
        obs = exact["sumB_mean" if col.endswith("mean") else "sumB_diag"]["zeta_max"]
        ax.axhline(obs, color=color, lw=0.9, ls="--")
        ax.plot([], [], "-", color=color, lw=1.2, label=label)
    ax.set_yscale("symlog", linthresh=0.5, linscale=1.6)
    ax.set_ylim(-0.1, 70.0)
    ax.set_yticks([0, 0.2, 0.4, 1, 3, 10, 30], ["0", "0.2", "0.4", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xticks(x, [label for _, label in NULLS], fontsize=6.0)
    ax.set_ylabel(r"$\max_s\zeta$", fontsize=8)
    ax.legend(loc="upper left", **SMALL)
    panel_label(ax, "(d)")

    ax = grid[1, 1]
    data = [samples[samples["mode"] == m]["R_max_sumB_mean"].to_numpy(float) for m, _ in NULLS]
    box = ax.boxplot(
        data, positions=x, widths=0.5, whis=(0, 100), patch_artist=True, manage_ticks=False
    )
    for patch in box["boxes"]:
        patch.set(facecolor="white", edgecolor=SERIES[1], linewidth=0.8)
    for part in ("whiskers", "caps", "medians"):
        for line in box[part]:
            line.set(color=SERIES[1], linewidth=0.8)
    ax.axhline(exact["sumB_mean"]["R_max"], color=SERIES[1], lw=0.9, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(x, [label for _, label in NULLS], fontsize=6.0)
    ax.set_ylabel(r"$\max_s R$", fontsize=8)
    panel_label(ax, "(e)")

    ax = grid[1, 2]
    y = np.arange(len(TRIALS))[::-1]
    for key, marker, color, face, label in (
        ("R_max", "o", SERIES[1], SERIES[1], r"$\max_s R$"),
        ("zeta_max", "s", SERIES[0], "white", r"$\max_s\zeta$"),
    ):
        vals = [bound["bounds"][k]["sumB_mean"][key] for k, _ in TRIALS]
        ax.axvline(exact["sumB_mean"][key], color=color, lw=0.9, ls="--")
        ax.plot(vals, y, marker, ms=3.4, color=color, mfc=face, mew=0.8, label=label)
    for yy, (key, label) in zip(y, TRIALS, strict=True):
        text = f"{label} ({bound['bounds'][key]['rank']})"
        ax.text(0.03, yy + 0.36, text, transform=ax.get_yaxis_transform(), fontsize=6.0, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 20.0)
    ax.set_ylim(-0.5, len(TRIALS) + 0.7)
    ax.set_yticks([])
    ax.grid(False, axis="y")
    ax.set_xlabel("upper bound from the trial space", fontsize=8)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.2, **SMALL)
    panel_label(ax, "(f)")

    n_sg, n_hs = curves["science-gallery"]["N"], curves["contact-high-school"]["N"]
    counts_by_mode = samples.groupby("mode").size()
    save_manuscript_and_preview(
        fig,
        figs / "F6_empirical",
        f"Empirical cores in which every node lies in at least three triangles: science gallery "
        f"(N = {n_sg}) and the high-school control (N = {n_hs}), unweighted layers. (a), (b) R(s) "
        "and zeta(s) for budget sumB and normalization mean (A = L1 / mean k1, B = L2 / mean k2). "
        "(c) Science gallery: number of nodes by the signs of the two Fiedler vectors. (d) "
        "Science gallery: max_s zeta under four nulls, budget sumB, normalizations mean and diag "
        f"(B = L2 / (2 mean k2)); boxes span the quartiles and whiskers the range of "
        f"{int(counts_by_mode['triadic'])} degree-preserving rewirings of the triadic layer or of "
        f"both layers and of {int(counts_by_mode['free'])} relabellings of the triadic layer "
        "(within triadic-degree bins, or free); dashed lines: observed values; the axis is linear "
        "below 0.5 and logarithmic above. (e) The same for max_s R, budget sumB, normalization "
        "mean. (f) Science gallery: Ritz upper bounds on max_s R (circles) and max_s zeta "
        "(squares), budget sumB, normalization mean, from six trial spaces built from the layers' "
        "own modes or communities (dimension in parentheses; cells are the three occupied sign "
        "cells of panel c); dashed lines: exact values. max_s over s = 0.1, ..., 0.9.",
    )
    return tab


def draw_all(docs: Path, figs: Path) -> None:
    """Draw F4 and F5 when their input tables are present."""
    figs.mkdir(parents=True, exist_ok=True)
    if (docs / "axis3" / "partB.csv").exists() and (docs / "sym_nullspace").exists():
        figure_f4(docs, figs)
    if (docs / "realdata_null" / "null_samples.csv").exists():
        figure_f5(docs, figs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--docs", default=str(root / "docs"))
    ap.add_argument("--figs", default=str(root / "figures" / "final"))
    args = ap.parse_args()
    draw_all(Path(args.docs), Path(args.figs))


if __name__ == "__main__":
    main()
