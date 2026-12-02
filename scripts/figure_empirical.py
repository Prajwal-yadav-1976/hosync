"""Fig. 6 (F6_empirical) from the outputs of scripts/empirical_screen.py.

Reads docs/results/empirical_curves.csv, empirical_nulls.csv, empirical_ritz.csv
and the sign table in docs/realdata_inspect/science-gallery_k2ge3.json, and
writes figures/final/F6_empirical (PDF and PNG preview). Also prints the null
statistics quoted in Sec. V.

    python scripts/figure_empirical.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hosync.plotting import (
    INK,
    INK2,
    SERIES,
    SURFACE,
    panel_label,
    save_manuscript_and_preview,
    style_axis,
)

SMALL = {"fontsize": 6.5, "frameon": False, "handlelength": 1.4, "labelspacing": 0.25}
NULLS = (
    ("triadic", "triadic\nrewired"),
    ("both", "both\nrewired"),
    ("binned", "relabel\n(bins)"),
    ("free", "relabel\n(free)"),
)
SHORT = {
    "weighted_cells_v23": "2 modes/layer, cut",
    "low_modes_uncut": "2 modes/layer",
    "weighted_cells": "Fiedler, cut",
    "louvain_joint": "Louvain overlaps",
    "fiedler_pair": "Fiedler vectors",
    "louvain_pairwise": "pairwise Louvain",
    "sign_cells": "sign cells",
}
TRIALS = (
    ("weighted_cells_v23", "two modes per layer, cut by cell"),
    ("low_modes_uncut", "two modes per layer, uncut"),
    ("weighted_cells", "Fiedler vectors, cut by cell"),
    ("louvain_joint", "Louvain overlap indicators"),
    ("fiedler_pair", "Fiedler vectors"),
    ("louvain_pairwise", "pairwise Louvain indicators"),
    ("sign_cells", "sign-cell indicators"),
)


def null_stats(nulls: pd.DataFrame) -> pd.DataFrame:
    """Observed value, null mean and sd, z and the fraction of nulls at or above it."""
    obs = nulls[nulls["mode"] == "observed"].iloc[0]
    rows = []
    for mode, _ in NULLS:
        g = nulls[nulls["mode"] == mode]
        for col in ("zeta_sup_mean", "zeta_sup_diag", "N_zeta_sup", "R_sup", "N_R_sup"):
            v = g[col].to_numpy(float)
            mu, sd = float(np.mean(v)), float(np.std(v))
            rows.append(
                {
                    "mode": mode,
                    "observable": col,
                    "samples": len(v),
                    "observed": float(obs[col]),
                    "null_mean": mu,
                    "null_sd": sd,
                    "z": (float(obs[col]) - mu) / sd if sd > 0 else np.nan,
                    "frac_ge_observed": float(np.mean(v >= obs[col])),
                    "frac_peripheral": float(np.mean(g["flag"] == "peripheral")),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Draw F6 and write the null statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--figs", default="figures/final")
    args = ap.parse_args()
    rev = Path(args.docs) / "results"
    cur = pd.read_csv(rev / "empirical_curves.csv")
    nulls = pd.read_csv(rev / "empirical_nulls.csv")
    nulls = nulls[nulls["dataset"] == "science-gallery"]
    ritz = pd.read_csv(rev / "empirical_ritz.csv").set_index("space")
    sign = json.loads(
        (Path(args.docs) / "realdata_inspect" / "science-gallery_k2ge3.json").read_text()
    )["sign_table_mean_norm"]
    stats = null_stats(nulls)
    stats.to_csv(rev / "empirical_null_stats.csv", index=False, float_format="%.6g")
    print(stats.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    fig = plt.figure(figsize=(7.0, 4.8), layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    top, bottom = fig.subfigures(2, 1, hspace=0.04, facecolor="none")
    grid = np.array(
        [top.subplots(1, 3), bottom.subplots(1, 3, gridspec_kw={"width_ratios": (1, 1, 1.1)})]
    )
    for ax in grid.ravel():
        style_axis(ax)
    names = (
        ("science-gallery", "science gallery", SERIES[1]),
        ("contact-high-school", "high school", SERIES[0]),
    )
    for ax, col, ylabel, tag in (
        (grid[0, 0], "R", r"$R(s)$", "(a)"),
        (grid[0, 1], "zeta_mean", r"$\zeta(s)$", "(b)"),
    ):
        for name, label, color in names:
            g = cur[cur["dataset"] == name]
            ax.plot(g["s"], g[col], "-", lw=1.0, color=color, label=label)
            if col == "zeta_mean":
                ax.plot(g["s"], g["zeta_diag"], "--", lw=0.9, color=color)
                ax.plot(g["s"], g["zeta_N"], ":", lw=1.1, color=color)
            else:
                ax.plot(g["s"], g["R_N"], ":", lw=1.1, color=color)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(r"triadic weight $s$", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        panel_label(ax, tag)
    grid[0, 1].legend(loc="lower left", **{**SMALL, "fontsize": 6.0, "handlelength": 1.0})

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

    obs = nulls[nulls["mode"] == "observed"].iloc[0]
    x = np.arange(len(NULLS))
    for ax, cols, ylabel, tag in (
        (
            grid[1, 0],
            (
                ("zeta_sup_mean", SERIES[1], "mean"),
                ("zeta_sup_diag", SERIES[0], "diag"),
                ("N_zeta_sup", SERIES[2], r"$N(s)$"),
            ),
            r"$\mathrm{sup}_s\,\zeta$",
            "(d)",
        ),
        (
            grid[1, 1],
            (("R_sup", SERIES[1], "mean"), ("N_R_sup", SERIES[2], r"$N(s)$")),
            r"$\mathrm{sup}_s\,R$",
            "(e)",
        ),
    ):
        k = len(cols)
        for j, (col, color, label) in enumerate(cols):
            off = (j - (k - 1) / 2) * 0.26
            data = [nulls[nulls["mode"] == m][col].to_numpy(float) for m, _ in NULLS]
            box = ax.boxplot(
                data,
                positions=x + off,
                widths=0.22,
                whis=(0, 100),
                patch_artist=True,
                manage_ticks=False,
            )
            for patch in box["boxes"]:
                patch.set(facecolor="white", edgecolor=color, linewidth=0.8)
            for part in ("whiskers", "caps", "medians"):
                for line in box[part]:
                    line.set(color=color, linewidth=0.8)
            ax.axhline(float(obs[col]), color=color, lw=0.9, ls="--")
            ax.plot([], [], "-", color=color, lw=1.2, label=label)
        ax.set_yscale("symlog", linthresh=0.3, linscale=2.2)
        ax.set_ylim(-0.02, None)
        ax.minorticks_off()
        ax.set_xticks(x, [label for _, label in NULLS], fontsize=6.0)
        ax.set_xlim(-0.6, len(NULLS) - 0.4)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.legend(loc="upper left", **SMALL)
        panel_label(ax, tag)

    ax = grid[1, 2]
    trials = [(k, lab) for k, lab in TRIALS if k in ritz.index]
    y = np.arange(len(trials))[::-1]
    for key, marker, color, face, label in (
        ("R_sup", "o", SERIES[1], SERIES[1], r"$\mathrm{sup}_s\,R$"),
        ("zeta_sup_mean", "s", SERIES[0], "white", r"$\mathrm{sup}_s\,\zeta$"),
    ):
        ax.axvline(float(ritz.loc["exact", key]), color=color, lw=0.9, ls="--")
        ax.plot(
            [float(ritz.loc[k, key]) for k, _ in trials],
            y,
            marker,
            ms=3.4,
            color=color,
            mfc=face,
            mew=0.8,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.6, len(trials) + 0.4)
    ax.set_yticks(y, [f"{SHORT[k]} ({int(ritz.loc[k, 'rank'])})" for k, _ in trials], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.grid(False, axis="y")
    ax.set_xlabel("upper bound from trial space", fontsize=8)
    ax.legend(loc="upper right", ncol=1, **SMALL)
    panel_label(ax, "(f)")
    save_manuscript_and_preview(
        fig,
        Path(args.figs) / "F6_empirical",
        "Empirical cores (every node in at least three triangles, unweighted): science gallery "
        "and the "
        "high-school control. (a) R(s) and R_N(s) (dotted), (b) zeta(s) under mean (solid), diag "
        "(dashed) and N(s) (dotted), exact "
        "on 101 "
        "values of s. (c) Science gallery: nodes by the signs of the two Fiedler vectors. (d) "
        "sup_s zeta "
        "under mean, diag and N(s), and (e) sup_s R and sup_s R_N, for four nulls: "
        "degree-preserving "
        "rewiring of the triadic layer or of both layers, relabelling of the triadic layer within "
        "triadic-degree bins or freely; boxes: quartiles, whiskers: range; dashed: observed. (f) "
        "Ritz "
        "upper bounds on sup_s R and sup_s zeta (mean) from trial spaces built from the layers' "
        "own "
        "modes or communities (dimension in parentheses); dashed: exact.",
        pad_inches=0.12,
    )


if __name__ == "__main__":
    main()
