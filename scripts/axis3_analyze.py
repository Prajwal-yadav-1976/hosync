"""Tables and figures for Axis 3 from results/axis3/instances.csv.

    python scripts/axis3_analyze.py
    python scripts/axis3_analyze.py --inp results/axis3_quick/instances.csv \
        --docs /tmp/a3 --figs /tmp/a3

Writes alpha_c.csv, contrast.csv, partB.csv and summary.md to --docs and PNG
figures to --figs. Estimators:

alpha_half_B     last upward crossing of 0.5 by the mean |<v2(B), u2>| (pilot estimator)
alpha_half_dcB   same for the random-walk (degree-corrected) Fiedler vector of L2
alpha_half_A2    same for the second eigenvector of A2
alpha_nb         crossing of 0.5 by the fraction of realizations whose second real
                 non-backtracking eigenvalue exceeds sqrt(Perron root)
alpha_c_pred     [1 + sqrt((kappa - 1)/2)] / kappa, kappa = mean <k2^2>/<k2>
                 (hypertree threshold, untested for heterogeneous degrees)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hosync.observables import VARIANTS
from hosync.plotting import INK2, MARKERS, SERIES, new_figure, save_with_caption
from hosync.probes.threshold import alpha_c_exact

CONV = (
    "Heterogeneous degrees: A = L1 / K1_bar, B = L2 / K2_bar (norm mean); norm diag uses "
    "L2 / (2 K2_bar); norm node is undefined here. Overlaps and alpha_c do not depend on the "
    "budget convention."
)
LABELS = {
    0: "hom",
    1: "uni2",
    2: "poi",
    3: "nb0.5",
    4: "nb1.0",
    5: "nb1.0 indep",
}
N_BOOT = 300


def crossing(x: np.ndarray, y: np.ndarray, level: float = 0.5) -> float:
    """x where y last crosses ``level`` from below, by linear interpolation."""
    below = np.flatnonzero(y < level)
    if len(below) == 0:
        return float(x[0]) if len(y) and y[0] >= level else float("nan")
    if below[-1] == len(y) - 1:
        return float("nan")
    i = below[-1]
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def boot_crossing(g: pd.DataFrame, col: str, rng: np.random.Generator) -> tuple[float, float]:
    """Crossing of the realization mean and its bootstrap sd (realizations resampled per alpha)."""
    groups = [(a, s[col].to_numpy(float)) for a, s in g.groupby("alpha_block")]
    xs = np.array([a for a, _ in groups])
    point = crossing(xs, np.array([np.nanmean(v) for _, v in groups]))
    reps = []
    for _ in range(N_BOOT):
        y = np.array([np.nanmean(rng.choice(v, size=len(v))) for _, v in groups])
        reps.append(crossing(xs, y))
    reps = np.array(reps)
    sd = float(np.nanstd(reps)) if np.isfinite(reps).sum() > 1 else float("nan")
    return point, sd


def alpha_c_table(a: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Measured and predicted thresholds per (N, k2_target, cond)."""
    a = a.copy()
    a["nb_detect"] = (a["nb_second_real"] > np.sqrt(a["nb_perron"])).astype(float)
    rows = []
    for (n, k2, ci), g in a.groupby(["N", "k2_target", "cond"]):
        kappa = float(g["k2_kappa"].mean())
        row = {
            "N": n,
            "k2_target": k2,
            "cond": LABELS[ci],
            "reps": int(g["rep"].nunique()),
            "k2_cv": float(g["k2_cv"].mean()),
            "kappa": kappa,
            "alpha_c_pred": alpha_c_exact(kappa),
            "alpha_c_hom_formula": alpha_c_exact(float(k2)),
        }
        for name, col in (
            ("alpha_nb", "nb_detect"),
            ("alpha_half_B", "ov_B_u2"),
            ("alpha_half_dcB", "ov_dcB_u2"),
            ("alpha_half_A2", "ov_A2_u2"),
            ("alpha_half_rwB", "rw_ov_B_u2"),
        ):
            if col not in g.columns:
                continue
            row[name], row[name + "_sd"] = boot_crossing(g, col, rng)
        rows.append(row)
    return pd.DataFrame(rows)


def contrast_table(a: pd.DataFrame) -> pd.DataFrame:
    """DeltaR, zeta and peripheral fractions per (N, k2_target, cond, variant).

    DeltaR = 1 - R(0.98) / R(0), the relative drop of the residual across alpha.
    """
    rows = []
    for (n, k2, ci), g in a.groupby(["N", "k2_target", "cond"]):
        lo, hi = g[g["alpha_block"] == 0.0], g[g["alpha_block"] == g["alpha_block"].max()]
        means = g.groupby("alpha_block").mean(numeric_only=True)
        for var in [v for v in (*VARIANTS, "sumB_sym") if f"R_max_{v}" in g.columns]:
            fl = "rw_flag" if var.endswith("sym") else "flag"
            r0, r1 = lo[f"R_max_{var}"].mean(), hi[f"R_max_{var}"].mean()
            rows.append(
                {
                    "N": n,
                    "k2_target": k2,
                    "cond": LABELS[ci],
                    "variant": var,
                    "R_max_a0": r0,
                    "R_max_ahigh": r1,
                    "DeltaR": (r0 - r1) / r0,
                    "R_max_peak_over_alpha": means[f"R_max_{var}"].max(),
                    "zeta_max_over_alpha": means[f"zeta_max_{var}"].max(),
                    "frac_instances_zeta_pos": float((g[f"zeta_max_{var}"] > 0).mean()),
                    "frac_peripheral_a0": float((lo[fl] == "peripheral").mean()),
                    "frac_peripheral_ahigh": float((hi[fl] == "peripheral").mean()),
                    "frac_peripheral_all": float((g[fl] == "peripheral").mean()),
                }
            )
            if var == "sumB_sym" and "ground_cos_sym" in g.columns:
                rows[-1]["ground_cos_mean"] = float(g["ground_cos_sym"].mean())
                rows[-1]["lam1_over_lam2_max"] = float(g["lam1_over_lam2_max_sumB_sym"].max())
                rows[-1]["frac_R_min_negative"] = float((g["R_min_sumB_sym"] < -1e-10).mean())
    return pd.DataFrame(rows)


def part_b_table(b: pd.DataFrame) -> pd.DataFrame:
    """Misalignment results per (N, cond, p)."""
    zcols = [f"zeta_max_{v}" for v in VARIANTS]
    b = b.copy()
    b["zeta_pos_all"] = (b[zcols] > 0).all(axis=1)
    b["sin2"] = 1.0 - b["ov_A_B"] ** 2
    rows = []
    for (n, ci, p), g in b.groupby(["N", "cond", "p_swap"]):
        row = {
            "N": n,
            "cond": LABELS[ci],
            "p_swap": p,
            "reps": len(g),
            "frac_zeta_pos_all_four": float(g["zeta_pos_all"].mean()),
            "sin2_mean": float(g["sin2"].mean()),
            "R_max_sumB_mean": float(g["R_max_sumB_mean"].mean()),
            "frac_peripheral": float((g["flag"] == "peripheral").mean()),
        }
        for v in VARIANTS:
            row[f"zeta_max_{v}"] = float(g[f"zeta_max_{v}"].mean())
        if "zeta_max_sumB_sym" in g.columns:
            row["frac_zeta_pos_sym"] = float((g["zeta_max_sumB_sym"] > 0).mean())
            row["zeta_max_sumB_sym"] = float(g["zeta_max_sumB_sym"].mean())
            row["R_max_sumB_sym"] = float(g["R_max_sumB_sym"].mean())
            row["frac_rw_peripheral"] = float((g["rw_flag"] == "peripheral").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Plain markdown table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fig_overlap(a: pd.DataFrame, ac: pd.DataFrame, figs: Path) -> None:
    """Mean |<v2(B), u2>| and the random-walk version against alpha, per condition."""
    n = a["N"].max()
    ks = sorted(a["k2_target"].unique())
    fig, axes = new_figure(len(ks), width=4.4, height=3.6)
    for ax, k2 in zip(axes, ks, strict=True):
        for ci in sorted(a["cond"].unique()):
            g = a[(a["N"] == n) & (a["k2_target"] == k2) & (a["cond"] == ci)]
            m = g.groupby("alpha_block").mean(numeric_only=True)
            ax.plot(
                m.index,
                m["ov_B_u2"],
                "-",
                marker=MARKERS[ci % 6],
                ms=3,
                color=SERIES[ci % 6],
                lw=1.2,
                label=LABELS[ci],
            )
            ax.plot(m.index, m["ov_dcB_u2"], ":", color=SERIES[ci % 6], lw=1.0)
            pred = ac[(ac["N"] == n) & (ac["k2_target"] == k2) & (ac["cond"] == LABELS[ci])]
            if len(pred):
                ax.axvline(
                    float(pred["alpha_c_pred"].iloc[0]),
                    color=SERIES[ci % 6],
                    ls="--",
                    lw=0.7,
                    alpha=0.7,
                )
        ax.set_title(f"mean k2 = {k2}, N = {n}", fontsize=9)
        ax.set_xlabel("alpha_block")
        ax.set_ylabel("|<v2(B), u2>|")
        ax.legend(fontsize=6.5, frameon=False)
    save_with_caption(
        fig,
        figs / "overlap_vs_alpha.png",
        "Solid: Fiedler vector of B; dotted: random-walk Fiedler vector of L2; dashed verticals: "
        "predicted alpha_c(kappa). Mean over realizations. " + CONV,
    )


def fig_alpha_c(ac: pd.DataFrame, figs: Path) -> None:
    """Measured thresholds against the kappa prediction."""
    fig, (ax,) = new_figure(1, width=4.8, height=4.0)
    est = (
        ("alpha_nb", "non-backtracking exit"),
        ("alpha_half_B", "Fiedler of B, 0.5"),
        ("alpha_half_dcB", "random-walk Fiedler, 0.5"),
    )
    for i, (col, lab) in enumerate(est):
        ax.errorbar(
            ac["alpha_c_pred"],
            ac[col],
            yerr=ac[col + "_sd"],
            fmt=MARKERS[i],
            color=SERIES[i],
            ms=4,
            capsize=2,
            label=lab,
            alpha=0.85,
        )
    lo, hi = 0.1, 0.7
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("predicted alpha_c(kappa)")
    ax.set_ylabel("measured")
    ax.legend(fontsize=7, frameon=False)
    save_with_caption(
        fig,
        figs / "alpha_c_measured_vs_pred.png",
        "One point per (N, mean k2, condition); bootstrap sd over realizations. " + CONV,
    )


def fig_contrast(con: pd.DataFrame, figs: Path) -> None:
    """DeltaR and peripheral fraction per condition, primary convention."""
    c = con[con["variant"] == "sumB_mean"]
    n = c["N"].max()
    c = c[c["N"] == n]
    fig, axes = new_figure(2, width=4.2, height=3.4)
    order = [LABELS[i] for i in range(6) if LABELS[i] in set(c["cond"])]
    x = np.arange(len(order))
    for j, k2 in enumerate(sorted(c["k2_target"].unique())):
        s = c[c["k2_target"] == k2].set_index("cond").reindex(order)
        axes[0].plot(x, s["DeltaR"], MARKERS[j], color=SERIES[j], label=f"mean k2 = {k2}")
        axes[1].plot(
            x, s["frac_peripheral_all"], MARKERS[j], color=SERIES[j], label=f"mean k2 = {k2}"
        )
    for ax, yl in zip(
        axes, ("DeltaR = 1 - R(0.98) / R(0)", "fraction peripheral Fiedler pair"), strict=True
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=30, fontsize=7)
        ax.set_ylabel(yl)
        ax.legend(fontsize=7, frameon=False)
    save_with_caption(
        fig,
        figs / "contrast_by_condition.png",
        f"N = {n}. Budget sumB, norm mean; all four conventions in contrast.csv. "
        "Peripheral: participation number < 10 nodes or degree mass < 0.5 (screen_flag). " + CONV,
    )


def fig_part_b(pb: pd.DataFrame, figs: Path) -> None:
    """Fraction of realizations with zeta > 0 under all four conventions, against p."""
    n = pb["N"].max()
    fig, axes = new_figure(2, width=4.2, height=3.4)
    for i, cond in enumerate([LABELS[k] for k in range(6)]):
        s = pb[(pb["N"] == n) & (pb["cond"] == cond)].sort_values("p_swap")
        if s.empty:
            continue
        axes[0].plot(
            s["p_swap"],
            s["frac_zeta_pos_all_four"],
            "-",
            marker=MARKERS[i],
            ms=3,
            color=SERIES[i],
            label=cond,
        )
        axes[1].plot(
            s["p_swap"],
            s["zeta_max_sumB_mean"],
            "-",
            marker=MARKERS[i],
            ms=3,
            color=SERIES[i],
            label=cond,
        )
    axes[0].set_ylabel("fraction zeta > 0, all four conventions")
    axes[1].set_ylabel("mean max_s zeta (sumB, mean)")
    axes[1].axhline(0, color=INK2, lw=0.6)
    for ax in axes:
        ax.set_xlabel("swapped fraction p")
        ax.legend(fontsize=6.5, frameon=False)
    save_with_caption(
        fig,
        figs / "partB_zeta.png",
        f"Axis 2 under heterogeneity, N = {n}, alpha_block = 0.9, mean k2 = 12. " + CONV,
    )


def main() -> None:
    """Build every table and figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/axis3/instances.csv")
    ap.add_argument("--docs", default="docs/axis3")
    ap.add_argument("--figs", default="figures/axis3")
    args = ap.parse_args()
    docs, figs = Path(args.docs), Path(args.figs)
    docs.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.inp)
    rng = np.random.default_rng(20261108)
    a, b = df[df["part"] == "A"], df[df["part"] == "B"]

    ac = alpha_c_table(a, rng)
    con = contrast_table(a)
    pb = part_b_table(b)
    ac.to_csv(docs / "alpha_c.csv", index=False, float_format="%.5g")
    con.to_csv(docs / "contrast.csv", index=False, float_format="%.5g")
    pb.to_csv(docs / "partB.csv", index=False, float_format="%.5g")
    fig_overlap(a, ac, figs)
    fig_alpha_c(ac, figs)
    fig_contrast(con, figs)
    fig_part_b(pb, figs)

    show_ac = [
        "N",
        "k2_target",
        "cond",
        "reps",
        "k2_cv",
        "kappa",
        "alpha_c_pred",
        "alpha_nb",
        "alpha_half_B",
        "alpha_half_B_sd",
        "alpha_half_dcB",
        "alpha_half_rwB",
        "alpha_half_A2",
    ]
    show_con = [
        "N",
        "k2_target",
        "cond",
        "DeltaR",
        "R_max_peak_over_alpha",
        "zeta_max_over_alpha",
        "frac_peripheral_all",
    ]
    show_b = [
        "N",
        "cond",
        "p_swap",
        "reps",
        "frac_zeta_pos_all_four",
        "sin2_mean",
        "R_max_sumB_mean",
        "frac_peripheral",
        "frac_zeta_pos_sym",
        "zeta_max_sumB_sym",
        "R_max_sumB_sym",
        "frac_rw_peripheral",
    ]
    text = [
        "# Axis 3: degree heterogeneity",
        "",
        f"Generated by scripts/axis3_analyze.py from {args.inp} ({len(df)} instances).",
        "",
        CONV,
        "",
        "## Thresholds",
        "",
        to_markdown(ac[[c for c in show_ac if c in ac.columns]]),
        "",
        "## DeltaR and zeta, budget sumB, norm mean (all four in contrast.csv)",
        "",
        to_markdown(con[con["variant"] == "sumB_mean"][show_con]),
        "",
        "## DeltaR and zeta, degree-normalized L_sym(s) (sumB_sym; peripheral from rw_flag)",
        "",
        to_markdown(
            con[con["variant"] == "sumB_sym"][
                [
                    c
                    for c in (
                        *show_con,
                        "ground_cos_mean",
                        "lam1_over_lam2_max",
                        "frac_R_min_negative",
                    )
                    if c in con.columns
                ]
            ]
        )
        if "sumB_sym" in set(con["variant"])
        else "not in this run",
        "",
        "## Part B: misalignment under heterogeneity",
        "",
        to_markdown(pb[[c for c in show_b if c in pb.columns]]),
        "",
    ]
    (docs / "summary.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
