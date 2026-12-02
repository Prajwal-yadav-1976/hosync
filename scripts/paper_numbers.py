# ruff: noqa: E501
"""Trace every number quoted in paper/main.tex to the committed result files.

Two lists:

checks()     : (fragment of main.tex, [(quoted number, value recomputed from a file in
               docs/)], source). The fragment must occur in main.tex (whitespace-
               insensitive) and every quoted number must equal the recomputed value at
               the quoted precision ("<x" means |value| < x).
parameters() : (fragment, [quoted numbers], reason) for numbers that are inputs, not
               results: grid values, sample sizes, thresholds of a screen, axis ranges,
               values of a closed-form expression stated in the text.

Coverage: every decimal number and every percentage in the body of main.tex (abstract
to bibliography, comments excluded) must be one of the quoted numbers of a check or a
parameter at that position. Integers are covered where they are results (counts).
Table I is written by scripts/table_empirical.py from docs/results/empirical_scan.csv
and docs/phase2/scan_new.csv and is not part of main.tex.

    python scripts/paper_numbers.py           write docs/number_trace.md
    python scripts/paper_numbers.py --check   exit 1 on any failure
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hosync.probes.rmt import tree_overlap
from hosync.probes.threshold import (
    alpha_c_exact,
    alpha_c_split,
    alpha_rq,
    half_overlap_alpha,
    split_dispersion,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FINAL = DOCS / "final_runs"
RES = DOCS / "results"
P1 = DOCS / "phase1"
P2 = DOCS / "phase2"
K2 = (4, 6, 9, 12, 16, 25)
EXTENDED = ("aligned", "partial", "misaligned")
NUM = re.compile(r"(?<![\w.^{])-?\d+\.\d+|(?<![\w.])\d+(?:\.\d+)?\\%")


def decimals(quoted: str) -> int:
    """Number of digits after the decimal point in a quoted number."""
    return len(quoted.split(".")[1]) if "." in quoted else 0


def agrees(quoted: str, value: float) -> bool:
    """True when value rounds to the quoted number at the quoted precision.

    A quoted number written with a leading "<" is an upper bound on |value|.
    """
    if quoted.startswith("<"):
        return abs(value) < float(quoted[1:])
    return abs(float(quoted) - value) <= 0.5 * 10.0 ** (-decimals(quoted)) + 1e-9


def squash(text: str) -> str:
    """Collapse all whitespace so that fragments match across line breaks."""
    return re.sub(r"\s+", " ", text)


def body() -> str:
    """Squashed main.tex from the abstract to the bibliography, without comments."""
    tex = (ROOT / "paper" / "main.tex").read_text()
    tex = tex[tex.index(r"\begin{abstract}") : tex.index(r"\bibliography")]
    return squash(re.sub(r"(?<!\\)%.*", "", tex))


def lo_hi(x) -> tuple[float, float]:
    """Smallest and largest value."""
    x = np.asarray(x, float)
    return float(np.nanmin(x)), float(np.nanmax(x))


def alpha_g(k: float, r: int = 3) -> float:
    """Threshold of the stub-matched graph with the projected degrees."""
    return float((1.0 + np.sqrt((r - 1) * k - 1.0)) / ((r - 1) * k))


def bulk_edge(k2: float) -> float:
    """lambda_e of B = L2 / k2."""
    return 2.0 - (1.0 + 2.0 * np.sqrt(2.0 * (k2 - 1.0))) / k2


def section_cells() -> list:
    """Sec. III A: four-cell bound."""
    f = pd.read_csv(RES / "misaligned_fits.csv")
    raw = pd.read_csv(RES / "raw" / "misaligned.csv")
    x, y = raw["R_sup_cell_ritz"].to_numpy(), raw["R_sup"].to_numpy()
    slope, icpt = np.polyfit(x, y, 1)
    r2_fit = 1 - np.sum((y - (slope * x + icpt)) ** 2) / np.sum((y - y.mean()) ** 2)
    r2_unfit = 1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2)
    src = "results/misaligned_fits.csv, results/raw/misaligned.csv"
    return [
        (
            r"$1056$ misaligned instances of Sec.~\ref{sec:misaligned} the supremum of this bound "
            r"over $s$ is never below $\sup_sR$ (smallest gap $0.047$) and exceeds it by $14\%$ to "
            r"$39\%$ on average",
            [
                ("1056", len(raw)),
                ("0.047", float((raw["R_sup_cell_ritz"] - raw["R_sup"]).min())),
                ("14", f["cell_over_mean_pct"].min()),
                ("39", f["cell_over_mean_pct"].max()),
            ],
            src,
        ),
        (
            r"slope $0.83$ to $0.96$, intercept $-0.05$ to $+0.10$ and coefficient of determination "
            r"$0.994$ to $0.9994$ within each $(\alpha,k_2)$, and slope $0.91$ with coefficient of "
            r"determination $0.998$ over all instances",
            [
                ("0.83", f["cell_line_slope"].min()),
                ("0.96", f["cell_line_slope"].max()),
                ("-0.05", f["cell_line_intercept"].min()),
                ("0.10", f["cell_line_intercept"].max()),
                ("0.994", f["cell_line_r2"].min()),
                ("0.9994", f["cell_line_r2"].max()),
                ("0.91", slope),
                ("0.998", r2_fit),
            ],
            src,
        ),
        (
            r"the bound has coefficient of determination $0.81$ to $0.98$ ($0.97$ pooled)",
            [
                ("0.81", f["cell_unfit_r2"].min()),
                ("0.98", f["cell_unfit_r2"].max()),
                ("0.97", r2_unfit),
            ],
            src,
        ),
    ]


def section_threshold() -> list:
    """Sec. III B: threshold, projected graph, finite-size checks, r = 4, q = 3."""
    out = []
    gap = [alpha_c_exact(k) - alpha_g(k) for k in K2]
    out.append(
        (
            r"which lies $0.019$ to $0.10$ below $\alpha_c$ for $k_2=4$ to $25$",
            [("0.019", min(gap)), ("0.10", max(gap))],
            "Eqs. (alphac), (alphag)",
        )
    )
    g = pd.read_csv(RES / "graph_control.csv")
    gm = g.groupby(["ensemble", "k2", "offset"], as_index=False).agg(
        ov2=("ov2", "mean"), reps=("rep", "nunique"), n=("N", "first")
    )
    at = lambda off, ens, kmax=99: gm[  # noqa: E731
        np.isclose(gm["offset"], off) & (gm["ensemble"] == ens) & (gm["k2"] <= kmax)
    ]["ov2"]
    out.append(
        (
            r"$N=8064$, four realizations]: at $\alpha=\alpha_c-0.02$ the squared overlap of the slow "
            r"mode with the block vector is $0.05$ to $0.55$ for the graph and $0.008$ to $0.09$ for "
            r"the hypergraph, and for $k_2\le9$ at $\alpha_c-0.04$ it is $0.17$ to $0.41$ against at "
            r"most $0.02$",
            [
                ("8064", gm["n"].iloc[0]),
                ("0.02", 0.02),
                ("0.05", at(-0.02, "graph").min()),
                ("0.55", at(-0.02, "graph").max()),
                ("0.008", at(-0.02, "hypergraph").min()),
                ("0.09", at(-0.02, "hypergraph").max()),
                ("0.04", 0.04),
                ("0.17", at(-0.04, "graph", 9).min()),
                ("0.41", at(-0.04, "graph", 9).max()),
                ("0.02", at(-0.04, "hypergraph", 9).max()),
            ],
            "results/graph_control.csv",
        )
    )
    per_n = pd.read_csv(FINAL / "threshold_per_N.csv")
    f_per_n = pd.read_csv(FINAL / "threshold_fine_per_N.csv")
    f = pd.read_csv(FINAL / "threshold_fine_fits.csv")
    big, small = per_n[per_n["N"] == per_n["N"].max()], per_n[per_n["N"] == per_n["N"].min()]
    fbig = f_per_n[f_per_n["N"] == f_per_n["N"].max()]
    zeros = f[["alpha_0_inf", "alpha_0_inf_exp12", "alpha_0_inf_exp23"]]
    zmin = zeros.min(axis=1)
    d_c = zeros.sub(f["alpha_c_closed_form"], axis=0)
    d_s = zeros.sub(f["alpha_c_split"], axis=0)
    ag = f["k2"].map(alpha_g)
    src = "final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv"
    k9 = f[f["k2"] == 9].iloc[0]
    out += [
        (
            r"falls from $0.07$--$0.09$ at $N=1008$ to $0.02$--$0.03$ at $N=16128$ on the coarse grid",
            [
                ("0.07", small["ov2_rms_vs_tree"].min()),
                ("0.09", small["ov2_rms_vs_tree"].max()),
                ("0.02", big["ov2_rms_vs_tree"].min()),
                ("0.03", big["ov2_rms_vs_tree"].max()),
            ],
            src,
        ),
        (
            r"stays $0.006$ to $0.022$ above $\alpha_c$ at $N=16128$",
            [
                ("0.006", (fbig["alpha_half"] - fbig["alpha_c_closed_form"]).min()),
                ("0.022", (fbig["alpha_half"] - fbig["alpha_c_closed_form"]).max()),
            ],
            src,
        ),
        (
            r"places that point $0.007$ to $0.020$ above $\alpha_c$",
            [
                ("0.007", min(half_overlap_alpha(k) - alpha_c_exact(k) for k in K2)),
                ("0.020", max(half_overlap_alpha(k) - alpha_c_exact(k) for k in K2)),
            ],
            "hosync.probes.threshold.half_overlap_alpha",
        ),
        (
            r"within $-0.0012$ to $+0.0017$ (bootstrap standard deviation $0.0006$ to $0.0023$)",
            [
                ("-0.0012", (fbig["alpha_half"] - fbig["alpha_half_tree"]).min()),
                ("0.0017", (fbig["alpha_half"] - fbig["alpha_half_tree"]).max()),
                ("0.0006", fbig["alpha_half_sd"].min()),
                ("0.0023", fbig["alpha_half_sd"].max()),
            ],
            src,
        ),
        (
            r"($10$ to $21$ fine-grid points per fit)",
            [("10", f_per_n["alpha_0_points"].min()), ("21", f_per_n["alpha_0_points"].max())],
            src,
        ),
        (
            r"zeros lie $-0.022$ to $+0.007$ from $\alpha_c$ (standard errors $0.003$ to $0.005$ at "
            r"$\gamma=1/3$)",
            [
                ("-0.022", d_c.min().min()),
                ("0.007", d_c.max().max()),
                ("0.003", f["alpha_0_inf_se"].min()),
                ("0.005", f["alpha_0_inf_se"].max()),
            ],
            src,
        ),
        (
            r"lowers the threshold by up to $0.017$",
            [("0.017", (f["alpha_c_closed_form"] - f["alpha_c_split"]).max())],
            src,
        ),
        (
            r"the extrapolated zeros lie $-0.007$ to $+0.011$ from this rounded threshold",
            [("-0.007", d_s.min().min()), ("0.011", d_s.max().max())],
            src,
        ),
        (
            r"the smallest extrapolated zero lies $0.014$ to $0.078$ above $\alpha_g$, $0.029$ to "
            r"$0.126$ above the binomial form and $0.032$ to $0.180$ above the Poisson form",
            [
                ("0.014", (zmin - ag).min()),
                ("0.078", (zmin - ag).max()),
                ("0.029", (zmin - f["alpha_c_binomial"]).min()),
                ("0.126", (zmin - f["alpha_c_binomial"]).max()),
                ("0.032", (zmin - f["alpha_c_poisson"]).min()),
                ("0.180", (zmin - f["alpha_c_poisson"]).max()),
            ],
            src,
        ),
        (
            r"$0.337\pm0.003$ ($0.327$ to $0.337$ over the three exponents) against "
            r"$\alpha_c=1/3$, $\alpha_g=0.285$, $0.250$ (binomial) and $0.236$ (Poisson)",
            [
                ("0.337", k9["alpha_0_inf"]),
                ("0.003", k9["alpha_0_inf_se"]),
                ("0.327", zeros[f["k2"] == 9].min(axis=1).iloc[0]),
                ("0.337", zeros[f["k2"] == 9].max(axis=1).iloc[0]),
                ("0.285", alpha_g(9)),
                ("0.250", k9["alpha_c_binomial"]),
                ("0.236", k9["alpha_c_poisson"]),
            ],
            src,
        ),
    ]
    u = pd.read_csv(P1 / "raw" / "uniform4.csv")
    uf = pd.read_csv(P1 / "uniform4_fits.csv")
    rms = {}
    for (n, k), gg in u.groupby(["N", "k"]):
        m = gg.groupby("alpha_block")["ov2"].mean()
        a = m.index.to_numpy(float)
        sel = a >= alpha_c_split(k, 4)
        tree = np.array(
            [float(tree_overlap(3 * x * k, k, r=4, dispersion=split_dispersion(x, k))) for x in a]
        )
        rms[(n, k)] = float(np.sqrt(np.mean((m.to_numpy()[sel] - tree[sel]) ** 2)))
    r_small = [v for (n, _), v in rms.items() if n == u["N"].min()]
    r_big = [v for (n, _), v in rms.items() if n == u["N"].max()]
    zcols = ["alpha_0_inf_13", "alpha_0_inf_12", "alpha_0_inf_23"]
    uz = uf[zcols]
    reps = u.groupby("N")["rep"].nunique()
    src4 = "phase1/raw/uniform4.csv, phase1/uniform4_fits.csv"
    out += [
        (
            r"$13$ ($N=1008$ to $16128$ with $16$ to $4$ realizations",
            [
                ("1008", u["N"].min()),
                ("16128", u["N"].max()),
                ("16", reps.max()),
                ("4", reps.min()),
            ],
            src4,
        ),
        (
            r"falling from $0.03$--$0.06$ at $N=1008$ to $0.012$--$0.026$ at $N=16128$",
            [
                ("0.03", min(r_small)),
                ("0.06", max(r_small)),
                ("0.012", min(r_big)),
                ("0.026", max(r_big)),
            ],
            src4,
        ),
        (
            r"lies within $0.0022$ of the hypertree value for all four $k$",
            [("<0.0022", (uf["alpha_half_Nmax"] - uf["alpha_half_tree"]).abs().max())],
            src4,
        ),
        (
            r"zeros lie $-0.014$ to $+0.010$ from the rounded threshold ($-0.025$ to $+0.001$ from",
            [
                ("-0.014", uz.sub(uf["alpha_c_split"], axis=0).min().min()),
                ("0.010", uz.sub(uf["alpha_c_split"], axis=0).max().max()),
                ("-0.025", uz.sub(uf["alpha_c"], axis=0).min().min()),
                ("0.001", uz.sub(uf["alpha_c"], axis=0).max().max()),
            ],
            src4,
        ),
        (
            r"smallest lies $0.039$ to $0.126$ above $\alpha_g(4)$, $0.056$ to $0.152$ above the "
            r"binomial form and $0.063$ to $0.197$ above the Poisson form",
            [
                ("0.039", uf["above_g"].min()),
                ("0.126", uf["above_g"].max()),
                ("0.056", uf["above_binom"].min()),
                ("0.152", uf["above_binom"].max()),
                ("0.063", uf["above_pois"].min()),
                ("0.197", uf["above_pois"].max()),
            ],
            src4,
        ),
    ]
    q = pd.read_csv(P1 / "q3.csv")
    qr = pd.read_csv(P1 / "raw" / "q3.csv")
    nmax = qr["N"].max()
    qm = qr[qr["N"] == nmax].groupby("alpha_block")["ov2"].mean()
    devs = [
        abs(v - float(tree_overlap(2 * a * 9, 9, r=3, dispersion=split_dispersion(a, 9))))
        for a, v in qm.items()
        if a >= 1 / 3 + 0.02 - 1e-9
    ]
    out.append(
        (
            r"lies at $0.317$ and $0.325$, against $0.319$ and $0.322$ for two blocks at the same "
            r"sizes, and at $N=16128$ the projection agrees with the two-block hypertree formula "
            r"within $0.004$",
            [
                ("0.317", q.loc[q["N"] == 4032, "alpha_0_q3"].iloc[0]),
                ("0.325", q.loc[q["N"] == 16128, "alpha_0_q3"].iloc[0]),
                ("0.319", q.loc[q["N"] == 4032, "alpha_0_q2"].iloc[0]),
                ("0.322", q.loc[q["N"] == 16128, "alpha_0_q2"].iloc[0]),
                ("16128", nmax),
                ("<0.004", max(devs)),
            ],
            "phase1/q3.csv, phase1/raw/q3.csv",
        )
    )
    return out


def section_shared() -> list:
    """Sec. IV A: shared communities."""
    out = []
    d = pd.read_csv(RES / "shared_decay.csv")
    ge6 = d[d["k2"] >= 6]
    out.append(
        (
            r"$1.60$ at $k_2=4$ to $0.34$ at $k_2=25$. At $\alpha_c$ it is $0.39$ to $0.13$. It "
            r"reaches a minimum of $0.12$ to $0.03$ at an $\alpha$ between $0.65$ and $0.98$, and for "
            r"$k_2\ge6$ it then rises again, by a factor of up to $2.4$, toward $\alpha=0.98$, where "
            r"it is $0.12$ to $0.075$",
            [
                ("1.60", d.loc[d["k2"] == 4, "R_alpha0"].iloc[0]),
                ("0.34", d.loc[d["k2"] == 25, "R_alpha0"].iloc[0]),
                ("0.39", d["R_at_alpha_c"].max()),
                ("0.13", d["R_at_alpha_c"].min()),
                ("0.12", d["R_min"].max()),
                ("0.03", d["R_min"].min()),
                ("0.65", d["alpha_at_R_min"].min()),
                ("0.98", d["alpha_at_R_min"].max()),
                ("2.4", ge6["rise_factor"].max()),
                ("0.98", 0.98),
                ("0.12", d["R_alpha098"].max()),
                ("0.075", d["R_alpha098"].min()),
            ],
            "results/shared_decay.csv",
        )
    )
    out.append(
        (
            r"The contrast $\Delta R=[R(0)-R(0.98)]/R(0)$ is $0.78$ to $0.93$",
            [("0.98", 0.98), ("0.78", d["DeltaR"].min()), ("0.93", d["DeltaR"].max())],
            "results/shared_decay.csv",
        )
    )
    c = pd.read_csv(FINAL / "axis1_checks.csv")
    sh = pd.read_csv(RES / "raw" / "shared.csv")
    co = sh[sh["grid"] == "coarse"]
    out.append(
        (
            r"(measured mean deviation below $0.001$, standard deviation $0.005$ to $0.012$ per "
            r"instance)",
            [
                ("<0.001", c["rq_dev_mean"].abs().max()),
                ("0.005", c["rq_dev_sd"].min()),
                ("0.012", c["rq_dev_sd"].max()),
            ],
            "final_runs/axis1_checks.csv",
        )
    )
    out.append(
        (
            r"(measured within $0.01$ for $\alpha\le\alpha_c-0.05$)",
            [
                ("0.01", c[["lam2B_minus_edge_min", "lam2B_minus_edge_max"]].abs().max().max()),
                ("0.05", 0.05),
            ],
            "final_runs/axis1_checks.csv",
        )
    )
    out.append(
        (
            r"($q_A=|\langle v_A,u\rangle|=0.990$ to $0.992$)",
            [("0.990", co["ov_A_u1"].min()), ("0.992", co["ov_A_u1"].max())],
            "results/raw/shared.csv",
        )
    )
    e = pd.read_csv(P1 / "raw" / "eigen.csv")
    es = e[e["set"] == "shared"].copy()
    es["alpha_c"] = es["k2"].map(alpha_c_exact)
    fd = es.dropna(subset=["R_slope0_fd"])
    low = es[es["alpha_block"] <= es["alpha_c"] - 0.05].copy()
    low["wBw"] = (low["vA_B_vA"] - low["qA2"] * low["uBu"]) / (1 - low["qA2"])
    low["pred"] = (2 - low["k2"].map(bulk_edge) - 2 * low["qA2"] * low["alpha_block"]) / low[
        "lam2_A"
    ]
    gm = low.groupby(["k2", "alpha_block"]).agg(
        w=("wBw", "mean"), meas=("R_slope0", "mean"), pred=("pred", "mean")
    )
    rel = (gm["meas"] - gm["pred"]) / gm["pred"]
    zz = pd.read_csv(P1 / "initial_slope.csv")
    src = "phase1/raw/eigen.csv, phase1/initial_slope.csv"
    out += [
        (
            r"relative $2\times10^{-4}$",
            [("<2", 1e4 * ((fd["R_slope0"] - fd["R_slope0_fd"]) / fd["R_slope0"]).abs().max())],
            src,
        ),
        (
            r"holds to within $5\%$: with the cross term included the measured value is $1.90$ to "
            r"$2.06$ (means over realizations for $\alpha\le\alpha_c-0.05$)",
            [
                ("<5", 100 * (gm["w"] / 2 - 1).abs().max()),
                ("1.90", gm["w"].min()),
                ("2.06", gm["w"].max()),
                ("0.05", 0.05),
            ],
            src,
        ),
        (
            r"lies within $-1.3\%$ to $+0.4\%$ of the measured slope",
            [("-1.3", 100 * rel.min()), ("0.4", 100 * rel.max())],
            src,
        ),
        (
            r"(coefficient of determination $0.9990$ to $0.9996$) vanishes at $0.99$ to $1.01$ times "
            r"$\arq/q_A^2$, with $q_A^2=0.981$ to $0.983$",
            [
                ("0.9990", zz["r2_linear"].min()),
                ("0.9996", zz["r2_linear"].max()),
                ("0.99", zz["ratio_to_rq_q2"].min()),
                ("1.01", zz["ratio_to_rq_q2"].max()),
                ("0.981", low["qA2"].min()),
                ("0.983", low["qA2"].max()),
            ],
            src,
        ),
    ]
    pts = pd.read_csv(RES / "shared_linear_points.csv")
    below = pts
    coarse = below[below["grid"] == "coarse"]
    sdg = pd.read_csv(RES / "shared_superdiffusion.csv")
    fine_ratios = sorted(sdg[sdg["grid"] == "fine"]["alpha_over_alpha_c"].round(3).unique())
    mm = sh.groupby(["grid", "k2", "alpha_block"], as_index=False)["R_sup"].mean()
    r0 = mm[(mm["grid"] == "coarse") & (mm["alpha_block"] == 0)].set_index("k2")["R_sup"]
    mm["ratio"] = mm["alpha_block"] / mm["k2"].map(alpha_c_exact)
    mm["dev"] = mm["R_sup"] / mm["k2"].map(r0) - (1 - mm["alpha_block"] / mm["k2"].map(alpha_rq))
    above = mm[(mm["grid"] == "fine") & (mm["ratio"] > 1.2 - 1e-6) & (mm["ratio"] <= 1.3 + 1e-6)]
    summ = parse_summary(RES / "summary.md")
    sp = pd.read_csv(P1 / "sup_over_slope.csv")
    out += [
        (
            r"On the coarse grid ($43$ points with $\alpha\le\alpha_c$) the root-mean-square "
            r"deviation is $0.008$",
            [
                ("43", len(coarse)),
                ("0.008", float(np.sqrt((coarse["dev"] ** 2).mean()))),
            ],
            "results/shared_linear_points.csv",
        ),
        (
            r"adds $21$ values $\alpha/\alpha_c=0.400,0.425,\dots,0.900$ and $8$ values from $0.95$ "
            r"to $1.30$ for every $k_2$; over the resulting $181$ points with $\alpha\le\alpha_c$ the "
            r"deviation is $0.010$, no single point deviates by more than $0.028$, and a free "
            r"rescaling $\arq\to c\,\arq$ gives $c=0.993$",
            [
                ("21", sum(1 for r in fine_ratios if r <= 0.9 + 1e-9)),
                ("0.400", min(fine_ratios)),
                ("0.425", sorted(fine_ratios)[1]),
                ("0.900", max(r for r in fine_ratios if r <= 0.9 + 1e-9)),
                ("8", sum(1 for r in fine_ratios if r > 0.9 + 1e-9)),
                ("0.95", min(r for r in fine_ratios if r > 0.9 + 1e-9)),
                ("1.30", max(fine_ratios)),
                ("181", len(below)),
                ("0.010", float(np.sqrt((below["dev"] ** 2).mean()))),
                ("0.028", below["dev"].abs().max()),
                ("0.993", summ["linear_best_c"]),
            ],
            "results/shared_linear_points.csv, results/summary.md",
        ),
        (
            r"(mean deviation $+0.047$ between $1.2$ and $1.3\,\alpha_c$)",
            [("0.047", above["dev"].mean()), ("1.2", 1.2), ("1.3", 1.3)],
            "results/shared_linear_points.csv",
        ),
        (
            r"realizations) differ by $5\%$ to $11\%$",
            [("5", 100 * sp["spread"].min()), ("11", 100 * sp["spread"].max())],
            "phase1/sup_over_slope.csv",
        ),
        (
            r"$\arq$ is $2.09$ to $2.12$ times the Poisson value $1/\sqrt{2k_2}$, and a Poisson "
            r"scale with a fitted factor ($2.09$, root-mean-square deviation $0.008$ against "
            r"$0.010$)",
            [
                ("2.09", min(alpha_rq(k) * np.sqrt(2 * k) for k in K2)),
                ("2.12", max(alpha_rq(k) * np.sqrt(2 * k) for k in K2)),
                ("2.09", summ["poisson_factor"]),
                ("0.008", summ["poisson_rms"]),
                ("0.010", summ["linear_rms_all"]),
            ],
            "results/summary.md",
        ),
    ]
    rl = pd.read_csv(RES / "robust_linear.csv")
    n_var = rl[(rl["k1"] == 10) & (rl["k1_in"] == 9)].set_index("N")
    strong = rl[
        (rl["N"] == 4032)
        & rl.apply(lambda r: (r.k1, r.k1_in) in {(8, 7), (12, 10), (20, 15), (20, 18)}, axis=1)
    ]
    w7 = rl[(rl["N"] == 4032) & (rl["k1"] == 10) & (rl["k1_in"] == 7)].iloc[0]
    w5 = rl[(rl["N"] == 4032) & (rl["k1"] == 10) & (rl["k1_in"] == 5)].iloc[0]
    w3 = rl[(rl["N"] == 4032) & (rl["k1"] == 10) & (rl["k1_in"] == 3)].iloc[0]
    rk = pd.read_csv(RES / "raw" / "robust_k1.csv")
    w3raw = rk[(rk["k1"] == 10) & (rk["k1_in"] == 3)]
    w3m = w3raw.groupby(["k2", "alpha_block"])["R_sup"].mean().reset_index()
    w3arg = w3m.loc[w3m.groupby("k2")["R_sup"].idxmax(), "alpha_block"]
    src = "results/robust_linear.csv, results/raw/robust_k1.csv"
    out += [
        (
            r"At $N=2016$ and $8064$ the root-mean-square deviation from Eq.~\eqref{eq:linear} is "
            r"$0.012$ and $0.011$ (largest single deviation $0.033$), and $\Delta R$ is $0.78$ to "
            r"$0.93$ at both sizes",
            [
                ("0.012", n_var.loc[2016, "linear_rms"]),
                ("0.011", n_var.loc[8064, "linear_rms"]),
                ("0.033", n_var.loc[[2016, 8064], "linear_maxdev"].max()),
                ("0.78", n_var.loc[[2016, 8064], "DeltaR_min"].min()),
                ("0.93", n_var.loc[[2016, 8064], "DeltaR_max"].max()),
            ],
            src,
        ),
        (
            r"where $|\langle v_A,u\rangle|\ge0.98$, the deviation is $0.010$ to $0.023$ (largest "
            r"single deviation $0.062$)",
            [
                ("0.98", strong["ov_A_u1_min"].min()),
                ("0.010", strong["linear_rms"].min()),
                ("0.023", strong["linear_rms"].max()),
                ("0.062", strong["linear_maxdev"].max()),
            ],
            src,
        ),
        (
            r"with $|\langle v_A,u\rangle|=0.94$ to $0.95$, the residual lies above the line by up "
            r"to $0.13$, and at $(10,5)$, with $0.72$ to $0.80$, by up to $0.29$",
            [
                ("0.94", w7["ov_A_u1_min"]),
                ("0.95", w7["ov_A_u1_max"]),
                ("0.13", w7["linear_maxdev"]),
                ("0.72", w5["ov_A_u1_min"]),
                ("0.80", w5["ov_A_u1_max"]),
                ("0.29", w5["linear_maxdev"]),
            ],
            src,
        ),
        (
            r"the trend reverses: $R$ is largest at $\alpha=0.98$ for every $k_2$",
            [("0.98", float(w3arg.min())), ("0.98", float(w3arg.max()))],
            src,
        ),
    ]
    assert w3["pairwise_detectable"] in (False, "False")
    on = pd.read_csv(RES / "shared_onset.csv").set_index("k2")
    sd = pd.read_csv(RES / "shared_superdiffusion.csv")
    k4 = sd[sd["k2"] == 4]
    k6 = sd[sd["k2"] == 6]
    frac_at = lambda s, r: s.loc[np.isclose(s["alpha_over_alpha_c"], r, atol=0.003), "frac_sd"]  # noqa: E731
    k9 = sh[sh["k2"] == 9]
    k9pass = k9[(k9["zeta_sup_mean"] > 1e-9) & (k9["zeta_sup_diag"] > 1e-9)]
    k4_09 = sh[(sh["k2"] == 4) & np.isclose(sh["alpha_block"], 0.9)]
    zmin09 = k4_09[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1)
    src = "results/shared_onset.csv, shared_superdiffusion.csv, raw/shared.csv"
    out += [
        (
            r"$k_2=4$ up to $\alpha=0.60$ ($1.08\,\alpha_c$; $6$ of $8$ at $1.10\,\alpha_c$, none "
            r"from $1.15\,\alpha_c$), where the smaller of the two suprema falls from $0.31$ at "
            r"$\alpha=0$ to $0.002$",
            [
                ("0.60", on.loc[4, "all_reps_up_to_alpha"]),
                ("1.08", on.loc[4, "all_reps_up_to_ratio"]),
                ("6", 8 * on.loc[4, "next_frac"]),
                ("1.10", on.loc[4, "next_alpha"] / on.loc[4, "alpha_c"]),
                (
                    "1.15",
                    k4[(k4["alpha_over_alpha_c"] > 1.14) & (k4["alpha_block"] < 0.85)][
                        "alpha_over_alpha_c"
                    ].min(),
                ),
                ("0.31", on.loc[4, "zmin_alpha0"]),
                ("0.002", on.loc[4, "zmin_last_full"]),
            ],
            src,
        ),
        (
            r"$k_2=6$ up to $\alpha_c$ ($4$ of $8$ at $\alpha=0.45$ and $2$ of $8$ at "
            r"$1.05\,\alpha_c$), where it falls from $0.059$ to $0.001$",
            [
                ("4", 8 * on.loc[6, "next_frac"]),
                ("0.45", on.loc[6, "next_alpha"]),
                ("2", 8 * frac_at(k6, 1.05).iloc[0]),
                ("1.05", 1.05),
                ("0.059", on.loc[6, "zmin_alpha0"]),
                ("0.001", on.loc[6, "zmin_last_full"]),
            ],
            src,
        ),
        (
            r"For $k_2=9$, $71$ of $400$ instances pass, all with suprema below $0.0004$",
            [
                ("71", len(k9pass)),
                ("400", len(k9)),
                ("<0.0004", k9pass[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1).max()),
            ],
            src,
        ),
        (
            r"($k_2=4$, $\alpha=0.90$: all $8$, with suprema near $0.001$)",
            [
                ("0.90", 0.9),
                ("8", len(k4_09)),
                ("8", int((zmin09 > 1e-9).sum())),
                ("0.001", float(zmin09.mean())),
            ],
            "results/raw/shared.csv",
        ),
    ]
    assert int(on["any_instance"].loc[[12, 16, 25]].sum()) == 0
    pred = [1.0 / bulk_edge(k) - 1.0 for k in K2]
    out += [
        (
            r"agrees with Eq.~\eqref{eq:slope} within $0.033$ for all six $k_2$ and both "
            r"normalizations (predicted $0.904$, $0.283$, $0$, $-0.119$, $-0.202$, $-0.289$ under "
            r"mean for $k_2=4$, $6$, $9$, $12$, $16$, $25$); single values of $\alpha$ deviate by up "
            r"to $0.044$ under mean and $0.088$ under diag",
            [
                ("0.033", summ["endpoint_pooled_maxdev"]),
                ("0.904", pred[0]),
                ("0.283", pred[1]),
                ("-0.119", pred[3]),
                ("-0.202", pred[4]),
                ("-0.289", pred[5]),
                ("0.044", summ["endpoint_maxdev_mean_only"]),
                ("0.088", summ["endpoint_maxdev"]),
            ],
            "results/summary.md; Eq. (slope)",
        ),
        (
            r"At $k_2=9$ it is positive in $35\%$ of these instances, with values from $-0.066$ to "
            r"$+0.016$",
            [
                ("35", 100 * summ["k9_endpoint_pos_frac"]),
                ("-0.066", summ["k9_endpoint_range"][0]),
                ("0.016", summ["k9_endpoint_range"][1]),
            ],
            "results/summary.md",
        ),
    ]
    assert abs(pred[2]) < 1e-12
    s = pd.read_csv(P1 / "raw" / "surrogate.csv")
    s["zmin"] = s[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1)
    h8 = s[(s["k2"] == 8) & (s["ensemble"] == "hypergraph")]
    g8 = s[(s["k2"] == 8) & (s["ensemble"] == "graph")]
    sg = pd.read_csv(P1 / "surrogate.csv")
    ks = s[s["k2"] == 9]
    k9h = ks[ks["ensemble"] == "hypergraph"]
    k9pass = k9h[(k9h["zeta_sup_mean"] > 1e-9) & (k9h["zeta_sup_diag"] > 1e-9)]
    lam_g8 = 2 - 2 * np.sqrt(2 * 8 - 1) / 8
    src = "phase1/raw/surrogate.csv, phase1/surrogate.csv"
    out += [
        (
            r"changes sign at $k_2=4+2\sqrt3\simeq7.46$ instead of $9$",
            [("7.46", 4 + 2 * np.sqrt(3))],
            "1/lambda_e^g - 1 = 0",
        ),
        (
            r"$+0.064$ for the hypergraph and $-0.031$ for the graph",
            [("0.064", 1 / bulk_edge(8) - 1), ("-0.031", 1 / lam_g8 - 1)],
            "Eq. (slope) with both bulk edges",
        ),
        (
            r"At $k_2=8$ all $32$ hypergraphs are superdiffusive under both normalizations "
            r"($\sup_s\zeta=0.003$ to $0.005$ under mean and $0.14$ to $0.24$ under diag), and none "
            r"of the $32$ graphs is under mean: their endpoint slopes are $-0.040$ to $-0.023$, "
            r"against $+0.050$ to $+0.070$ for the hypergraphs",
            [
                ("32", len(h8)),
                ("32", int((h8["zmin"] > 1e-9).sum())),
                ("0.003", h8["zeta_sup_mean"].min()),
                ("0.005", h8["zeta_sup_mean"].max()),
                ("0.14", h8["zeta_sup_diag"].min()),
                ("0.24", h8["zeta_sup_diag"].max()),
                ("32", len(g8)),
                ("-0.040", g8["zeta_endpoint_mean"].min()),
                ("-0.023", g8["zeta_endpoint_mean"].max()),
                ("0.050", h8["zeta_endpoint_mean"].min()),
                ("0.070", h8["zeta_endpoint_mean"].max()),
            ],
            src,
        ),
        (
            r"lies within $0.006$ of the predicted edge in every instance of both ensembles, and "
            r"the mean slopes lie within $0.007$ of the predictions",
            [
                ("<0.006", (s["lam2_B"] - s["lam_e_pred"]).abs().max()),
                ("<0.007", (sg["slope"] - sg["slope_pred"]).abs().max()),
            ],
            src,
        ),
        (
            r"$13$ of the $32$ hypergraphs pass, with suprema below $10^{-4}$",
            [
                ("13", len(k9pass)),
                ("32", len(k9h)),
                ("<1", 1e4 * k9pass["zmin"].max()),
            ],
            src,
        ),
    ]
    assert int((g8["zeta_sup_mean"] > 1e-9).sum()) == 0
    assert int((g8["zeta_sup_diag"] > 1e-9).sum()) == len(g8)
    return out


def section_misaligned() -> list:
    """Sec. IV B: misaligned communities."""
    f = pd.read_csv(RES / "misaligned_fits.csv")
    by = {a: g for a, g in f.groupby("alpha")}
    rm = pd.read_csv(RES / "robust_misaligned.csv")
    rmr = pd.read_csv(RES / "raw" / "robust_mis.csv")
    a912 = f[(f["alpha"] == 0.9) & (f["k2"] == 12)].iloc[0]
    weak = rm[(rm["k1"] == 10) & (rm["k1_in"] == 5)]
    rest = rm[~((rm["k1"] == 10) & (rm["k1_in"] == 5))]
    mean_sel = lambda k1, kin: rm[(rm["k1"] == k1) & (rm["k1_in"] == kin)]["slope"]  # noqa: E731
    base = f[f["k2"] == 12].set_index("alpha")["slope"]
    src = "results/misaligned_fits.csv"
    out = [
        (
            r"grows from $0.02$--$0.12$ at $p=0$ to $1$ at $p=0.5$",
            [("0.02", f["sin2_p0"].min()), ("0.12", f["sin2_p0"].max()), ("0.5", 0.5)],
            src,
        ),
        (
            r"$1.56$ to $1.66$ at $\alpha=0.7$, $2.27$ to $2.38$ at $0.8$, $3.65$ to $3.85$ at $0.9$ "
            r"and $6.71$ to $6.92$ at $0.98$ (coefficient of determination $0.91$ to $0.96$). At "
            r"$p=0.5$, $\sup_sR$ reaches $1.85$ to $7.69$",
            [
                ("1.56", by[0.7]["slope"].min()),
                ("1.66", by[0.7]["slope"].max()),
                ("0.7", 0.7),
                ("2.27", by[0.8]["slope"].min()),
                ("2.38", by[0.8]["slope"].max()),
                ("0.8", 0.8),
                ("3.65", by[0.9]["slope"].min()),
                ("3.85", by[0.9]["slope"].max()),
                ("0.9", 0.9),
                ("6.71", by[0.98]["slope"].min()),
                ("6.92", by[0.98]["slope"].max()),
                ("0.98", 0.98),
                ("0.91", f["r2_prop"].min()),
                ("0.96", f["r2_prop"].max()),
                ("0.5", 0.5),
                ("1.85", f["R_p05"].min()),
                ("7.69", f["R_p05"].max()),
            ],
            src,
        ),
        (
            r"$p=0.05$ on at $\alpha=0.9$ and $0.98$, from $p=0.10$ at $\alpha=0.8$, and from "
            r"$p=0.15$ ($k_2=6$, $12$; $3$ of $8$ at $p=0.10$ for $k_2=6$) or $p=0.20$ ($k_2=25$) at "
            r"$\alpha=0.7$",
            [
                ("0.05", by[0.9]["onset_p"].max()),
                ("0.05", by[0.98]["onset_p"].max()),
                ("0.9", 0.9),
                ("0.98", 0.98),
                ("0.10", by[0.8]["onset_p"].max()),
                ("0.8", 0.8),
                ("0.15", by[0.7].set_index("k2").loc[6, "onset_p"]),
                ("0.15", by[0.7].set_index("k2").loc[12, "onset_p"]),
                ("3", 8 * by[0.7].set_index("k2").loc[6, "frac_sd_before_onset"]),
                ("0.10", 0.10),
                ("0.20", by[0.7].set_index("k2").loc[25, "onset_p"]),
                ("0.7", 0.7),
            ],
            src,
        ),
        (
            r"At $p=0.5$, $\sup_s\zeta$ is $0.31$ to $6.22$ under the mean normalization and $0.92$ "
            r"to $4.59$ under diag; at $\alpha=0.9$, $k_2=12$ it is $2.52$ (mean) and $4.34$ (diag), "
            r"with $\sup_sR=4.49$",
            [
                ("0.5", 0.5),
                ("0.31", f["zmean_p05"].min()),
                ("6.22", f["zmean_p05"].max()),
                ("0.92", f["zdiag_p05"].min()),
                ("4.59", f["zdiag_p05"].max()),
                ("0.9", 0.9),
                ("2.52", a912["zmean_p05"]),
                ("4.34", a912["zdiag_p05"]),
                ("4.49", a912["R_p05"]),
            ],
            src,
        ),
        (
            r"(coefficient of determination $0.91$ to $0.95$, and $0.81$ to $0.83$ for the weak "
            r"$(10,5)$), with a slope that depends on the pairwise layer: from $0.75$ to $0.95$ at "
            r"$(10,5)$ and $1.25$ to $1.63$ at $(10,7)$ up to $2.34$ to $3.75$ at $(20,18)$, against "
            r"$2.31$ and $3.70$ at $(10,9)$",
            [
                ("0.91", rest["r2_prop"].min()),
                ("0.95", rest["r2_prop"].max()),
                ("0.81", weak["r2_prop"].min()),
                ("0.83", weak["r2_prop"].max()),
                ("0.75", mean_sel(10, 5).min()),
                ("0.95", mean_sel(10, 5).max()),
                ("1.25", mean_sel(10, 7).min()),
                ("1.63", mean_sel(10, 7).max()),
                ("2.34", mean_sel(20, 18).min()),
                ("3.75", mean_sel(20, 18).max()),
                ("2.31", base.loc[0.8]),
                ("3.70", base.loc[0.9]),
            ],
            "results/robust_misaligned.csv, misaligned_fits.csv",
        ),
    ]
    sdm = rmr.assign(sd=(rmr["zeta_sup_mean"] > 1e-9) & (rmr["zeta_sup_diag"] > 1e-9))
    pos = sdm[sdm["p"] >= 0.1 - 1e-9]
    w0 = sdm[(sdm["k1"] == 10) & (sdm["k1_in"] == 5) & (sdm["p"] == 0)]
    assert bool(pos["sd"].all()) and bool(w0["sd"].all())
    out.append(
        (
            r"realizations are superdiffusive under both normalizations from $p=0.10$",
            [("0.10", float(sorted(rmr["p"].unique())[1]))],
            "results/raw/robust_mis.csv",
        )
    )
    return out


def section_hetero() -> list:
    """Sec. IV C: heterogeneity."""
    thr = pd.read_csv(DOCS / "axis3" / "alpha_c.csv")
    t12 = thr[thr["k2_target"] == 12]
    tails = ["poi", "nb0.5", "nb1.0", "nb1.0 indep"]
    hp = pd.read_csv(RES / "hetero_peripheral.csv")
    heavy = hp[hp["spec"].isin(["poi", "nb0.5", "nb1.0"])]
    hc = pd.read_csv(RES / "hetero_contrast.csv")
    hb = pd.read_csv(RES / "hetero_partB.csv")
    summ = parse_summary(RES / "summary.md")
    raw = pd.read_csv(RES / "raw" / "hetero.csv")
    nb1 = hp[hp["spec"] == "nb1.0"]
    h05 = hb[(hb["p"] == 0.5) & (hb["N"] == 2004)]
    out = [
        (
            r"$N\in\{996,2004\}$, 4608 instances",
            [("4608", summ["n_ok"])],
            "results/summary.md",
        ),
        (
            r"from $0.30$ to $0.62$--$0.76$ for Poisson and heavier tails",
            [
                ("0.30", t12[t12["cond"] == "hom"]["alpha_half_B"].min()),
                ("0.30", t12[t12["cond"] == "hom"]["alpha_half_B"].max()),
                ("0.62", t12[t12["cond"].isin(tails)]["alpha_half_B"].min()),
                ("0.76", t12[t12["cond"].isin(tails)]["alpha_half_B"].max()),
            ],
            "axis3/alpha_c.csv",
        ),
        (
            r"(with the degrees of its own layer) below $0.5$. Under mean normalization a fraction "
            r"$0.62$ to $0.76$ of the instances on the $\alpha$ grid is peripheral",
            [
                ("0.5", 0.5),
                ("0.62", heavy["frac_peripheral_mean"].min()),
                ("0.76", heavy["frac_peripheral_mean"].max()),
            ],
            "results/hetero_peripheral.csv",
        ),
        (
            r"In all 4608 instances the zero mode holds to $7\times10^{-16}$ and $R_N$ is "
            r"non-negative (smallest value $-2\times10^{-16}$)",
            [
                ("4608", summ["n_ok"]),
                ("7", 1e16 * summ["zero_mode_max"]),
                ("-2", 1e16 * summ["R_N_min"]),
            ],
            "results/summary.md",
        ),
        (
            r"in $2.6\%$ of the instances, all with independent degrees",
            [("2.6", 100 * summ["frac_multi_peak"])],
            "results/summary.md",
        ),
        (
            r"at dispersion $1.0$ a fraction $0.19$ to $0.27$ (rank-matched) or $0.14$ to $0.24$ "
            r"(independent) still is",
            [
                ("1.0", 1.0),
                ("0.19", nb1[nb1["coupling"] == "comono"]["frac_peripheral_N"].min()),
                ("0.27", nb1[nb1["coupling"] == "comono"]["frac_peripheral_N"].max()),
                ("0.14", nb1[nb1["coupling"] == "indep"]["frac_peripheral_N"].min()),
                ("0.24", nb1[nb1["coupling"] == "indep"]["frac_peripheral_N"].max()),
            ],
            "results/hetero_peripheral.csv",
        ),
        (
            r"$\Delta R_N$ is $0.86$ to $0.90$ for homogeneous degrees, $0.81$ to $0.88$ for the "
            r"rank-matched families and $0.67$ to $0.84$ for independent ones",
            [
                ("0.86", hc[hc["spec"] == "hom"]["DeltaR_N"].min()),
                ("0.90", hc[hc["spec"] == "hom"]["DeltaR_N"].max()),
                (
                    "0.81",
                    hc[(hc["spec"] != "hom") & (hc["coupling"] == "comono")]["DeltaR_N"].min(),
                ),
                (
                    "0.88",
                    hc[(hc["spec"] != "hom") & (hc["coupling"] == "comono")]["DeltaR_N"].max(),
                ),
                ("0.67", hc[hc["coupling"] == "indep"]["DeltaR_N"].min()),
                ("0.84", hc[hc["coupling"] == "indep"]["DeltaR_N"].max()),
            ],
            "results/hetero_contrast.csv",
        ),
        (
            r"it is $4.58$ to $4.67$ at $p=0.5$, against $4.50$ for homogeneous degrees and $1.5$ to "
            r"$2.4$ under mean normalization for the Poisson and negative-binomial families. "
            r"Independent layer degrees reach $3.80$",
            [
                ("4.58", h05[(h05["spec"] != "hom") & (h05["coupling"] == "comono")]["R_N"].min()),
                ("4.67", h05[(h05["spec"] != "hom") & (h05["coupling"] == "comono")]["R_N"].max()),
                ("0.5", 0.5),
                ("4.50", h05[h05["spec"] == "hom"]["R_N"].iloc[0]),
                ("1.5", h05[h05["spec"].isin(["poi", "nb0.5", "nb1.0"])]["R_mean"].min()),
                ("2.4", h05[h05["spec"].isin(["poi", "nb0.5", "nb1.0"])]["R_mean"].max()),
                ("3.80", h05[h05["coupling"] == "indep"]["R_N"].iloc[0]),
            ],
            "results/hetero_partB.csv",
        ),
    ]
    zero = hb[hb["p"] == 0]
    pos = hb[hb["p"] >= 0.05 - 1e-9]
    assert bool((pos["frac_sdN"] == 1).all() and (pos["frac_sd_md"] == 1).all())
    assert bool((zero["frac_sd_md"] == 0).all())
    assert len(raw) == summ["n_ok"]
    return out


def section_eigenratio() -> list:
    """Sec. IV D: eigenratio."""
    e = pd.read_csv(P1 / "raw" / "eigen.csv")
    sh = e[e["set"] == "shared"].copy()
    sh["alpha_c"] = sh["k2"].map(alpha_c_exact)
    below = sh[sh["alpha_block"] <= sh["alpha_c"] + 1e-9]
    es = pd.read_csv(P1 / "eigenratio_shared.csv")
    a0 = es[es["alpha_block"] == 0].set_index("k2")
    a09 = es[np.isclose(es["alpha_block"], 0.9)]
    em = pd.read_csv(P1 / "eigenratio_misaligned.csv")
    rq = pd.read_csv(P1 / "eigenratio_rq_check.csv")
    assert len(rq) == 8
    mi = e[e["set"] == "misaligned"]
    pos = mi[mi["p"] >= 0.05 - 1e-9]
    assert bool((pos["Q_gain"] > 1e-9).all())
    assert bool((below["Q_gain"] > 1e-9).all())
    src = "phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv"
    return [
        (
            r"from $0.89$ at $k_2=4$ to $0.05$ at $k_2=25$, and positive in all $344$ instances with "
            r"$\alpha\le\alpha_c$",
            [
                ("0.89", a0.loc[4, "gain"]),
                ("0.05", a0.loc[25, "gain"]),
                ("344", len(below)),
            ],
            src,
        ),
        (
            r"($0.98$ to $1.01$ in eight instances we checked",
            [
                ("0.98", min(rq["vB_A_vB"].min(), rq["vN_A_vN"].min())),
                ("1.01", max(rq["vB_A_vB"].max(), rq["vN_A_vN"].max())),
            ],
            "phase1/eigenratio_rq_check.csv",
        ),
        (
            r"it reappears, at $0.02$ to $0.16$, where the layer gaps nearly cross ($\alpha=0.9$)",
            [("0.02", a09["gain"].min()), ("0.16", a09["gain"].max()), ("0.9", 0.9)],
            src,
        ),
        (
            r"from $1.7$ to $3.0$ at $\alpha=0$ to $12.6$ to $16.1$ at $\alpha=0.9$",
            [
                ("1.7", a0["Qmin"].min()),
                ("3.0", a0["Qmin"].max()),
                ("12.6", a09["Qmin"].min()),
                ("16.1", a09["Qmin"].max()),
                ("0.9", 0.9),
            ],
            src,
        ),
        (
            r"$\min_tQ$ is $2.4$ to $3.0$ for every $\alpha$ and $k_2$, close to the values for an "
            r"unstructured triadic layer, against $4.4$ to $18.3$ at $p=0$; there $G=0.84$ to $5.6$",
            [
                ("2.4", em["Qmin_p05"].min()),
                ("3.0", em["Qmin_p05"].max()),
                ("4.4", em["Qmin_p0"].min()),
                ("18.3", em["Qmin_p0"].max()),
                ("0.84", em["gain_p05"].min()),
                ("5.6", em["gain_p05"].max()),
            ],
            src,
        ),
        (
            r"$\lambda_2$ is $1.3$ to $7.1$ times its value at $p=0$, while $\lambda_N$ changes by a "
            r"factor $0.67$ to $1.15$",
            [
                ("1.3", em["lam2_ratio"].min()),
                ("7.1", em["lam2_ratio"].max()),
                ("0.67", em["lamN_ratio"].min()),
                ("1.15", em["lamN_ratio"].max()),
            ],
            src,
        ),
    ]


def section_empirical() -> list:
    """Sec. V: empirical hypergraphs and the pre-registered test."""
    scan = pd.read_csv(RES / "empirical_scan.csv")
    hs = scan[
        (scan["dataset"] == "contact-high-school") & (~scan["weighted"]) & (scan["min_k2"] == 3)
    ]
    hs = hs.iloc[0]
    sgc = scan[(scan["dataset"] == "science-gallery") & (scan["min_k2"] == 3)]
    sgu, sgw = sgc[~sgc["weighted"]].iloc[0], sgc[sgc["weighted"]].iloc[0]
    sg = json.loads((DOCS / "realdata_inspect" / "science-gallery_k2ge3.json").read_text())
    old = pd.read_csv(DOCS / "pilot_axis2" / "realdata_highschool.csv")
    row = old[(old["weighting"] == "unweighted") & (old["min_k2"] == 3)].iloc[0]
    spans = row.iloc[-5:-3].to_numpy(float)
    ns = pd.read_csv(RES / "empirical_null_stats.csv").set_index(["mode", "observable"])
    rz = pd.read_csv(RES / "empirical_ritz.csv").set_index("space")
    wk = scan[scan["dataset"].isin(["invs13", "invs15"])]
    out = [
        (
            r"one weighted setting of each workplace dataset ($N=54$ and $172$)",
            [
                ("54", wk[(wk["dataset"] == "invs13") & wk["weighted"]]["n_nodes"].min()),
                (
                    "172",
                    wk[(wk["dataset"] == "invs15") & wk["weighted"] & (wk["min_k2"] == 3)][
                        "n_nodes"
                    ].iloc[0],
                ),
            ],
            "results/empirical_scan.csv",
        ),
        (
            r"both Fiedler vectors lie $97$--$98\%$ in the span of the class indicators, "
            r"$\sin^2\theta=0.045$, $\sup_sR=0.057$",
            [
                ("97", 100 * spans.min()),
                ("98", 100 * spans.max()),
                ("0.045", hs["sin2_A_B"]),
                ("0.057", hs["R_sup"]),
            ],
            "pilot_axis2/realdata_highschool.csv, results/empirical_scan.csv",
        ),
        (
            r"$\sup_s\zeta=0.277$ (mean) and $0.053$ (diag) on a non-peripheral Fiedler pair",
            [("0.277", sgu["zeta_sup_mean"]), ("0.053", sgu["zeta_sup_diag"])],
            "results/empirical_scan.csv",
        ),
        (
            r"with $\sup_sR=0.447$",
            [("0.447", sgu["R_sup"])],
            "results/empirical_scan.csv",
        ),
        (
            r"(pairwise Louvain $Q=0.72$, triadic $Q=0.82$, normalized mutual information $0.78$)",
            [
                ("0.72", sg["louvain_pairwise"]["modularity"]),
                ("0.82", sg["louvain_triadic"]["modularity"]),
                ("0.78", sg["nmi_louvain_pairwise_vs_triadic"]),
            ],
            "realdata_inspect/science-gallery_k2ge3.json",
        ),
        (
            r"$\sin^2\theta=0.68$, the sign table",
            [("0.68", sgu["sin2_A_B"])],
            "results/empirical_scan.csv",
        ),
        (
            r"$\sup_s\zeta_N=0$, attained at the pairwise end, with $\sup_sR_N=0.219$. With "
            r"multiplicities as weights the same core is superdiffusive under all three operators "
            r"($\sup_s\zeta_N=0.147$)",
            [("0.219", sgu["N_R_sup"]), ("0.147", sgw["N_zeta_sup"])],
            "results/empirical_scan.csv",
        ),
        (
            r"Both happen: $\sup_sR=1.75\pm0.13$ against $0.447$ observed ($R_N$: $0.81\pm0.04$ "
            r"against $0.219$), and $\sup_s\zeta$ under diag exceeds the observed value in $88$ of "
            r"$100$ samples",
            [
                ("1.75", ns.loc[("triadic", "R_sup"), "null_mean"]),
                ("0.13", ns.loc[("triadic", "R_sup"), "null_sd"]),
                ("0.447", ns.loc[("triadic", "R_sup"), "observed"]),
                ("0.81", ns.loc[("triadic", "N_R_sup"), "null_mean"]),
                ("0.04", ns.loc[("triadic", "N_R_sup"), "null_sd"]),
                ("0.219", ns.loc[("triadic", "N_R_sup"), "observed"]),
                ("88", 100 * ns.loc[("triadic", "zeta_sup_diag"), "frac_ge_observed"]),
                ("100", ns.loc[("triadic", "zeta_sup_diag"), "samples"]),
            ],
            "results/empirical_null_stats.csv",
        ),
        (
            r"it does ($0.22\pm0.06$; the observed value is $3.8$ standard deviations above), under "
            r"$N(s)$ it does not ($R_N=0.281\pm0.018$, above the observed $0.219$)",
            [
                ("0.22", ns.loc[("both", "R_sup"), "null_mean"]),
                ("0.06", ns.loc[("both", "R_sup"), "null_sd"]),
                ("3.8", ns.loc[("both", "R_sup"), "z"]),
                ("0.281", ns.loc[("both", "N_R_sup"), "null_mean"]),
                ("0.018", ns.loc[("both", "N_R_sup"), "null_sd"]),
                ("0.219", ns.loc[("both", "N_R_sup"), "observed"]),
            ],
            "results/empirical_null_stats.csv",
        ),
        (
            r"($0.018\pm0.026$ and $0.020\pm0.030$)",
            [
                ("0.018", ns.loc[("triadic", "zeta_sup_mean"), "null_mean"]),
                ("0.026", ns.loc[("triadic", "zeta_sup_mean"), "null_sd"]),
                ("0.020", ns.loc[("both", "zeta_sup_mean"), "null_mean"]),
                ("0.030", ns.loc[("both", "zeta_sup_mean"), "null_sd"]),
            ],
            "results/empirical_null_stats.csv",
        ),
        (
            r"($\sup_s\zeta_N=0.15\pm0.02$ and $0.27\pm0.02$ against $0$)",
            [
                ("0.15", ns.loc[("triadic", "N_zeta_sup"), "null_mean"]),
                ("0.02", ns.loc[("triadic", "N_zeta_sup"), "null_sd"]),
                ("0.27", ns.loc[("both", "N_zeta_sup"), "null_mean"]),
                ("0.02", ns.loc[("both", "N_zeta_sup"), "null_sd"]),
            ],
            "results/empirical_null_stats.csv",
        ),
        (
            r"gives speed-ups of $17$ to $39$ under every operator",
            [
                (
                    "17",
                    min(
                        ns.loc[(m, o), "null_mean"]
                        for m in ("binned", "free")
                        for o in ("zeta_sup_mean", "zeta_sup_diag", "N_zeta_sup")
                    ),
                ),
                (
                    "39",
                    max(
                        ns.loc[(m, o), "null_mean"]
                        for m in ("binned", "free")
                        for o in ("zeta_sup_mean", "zeta_sup_diag", "N_zeta_sup")
                    ),
                ),
            ],
            "results/empirical_null_stats.csv",
        ),
        (
            r"($\sup_sR\le11.6$ against $0.447$)",
            [("11.6", rz.loc["sign_cells", "R_sup"]), ("0.447", rz.loc["exact", "R_sup"])],
            "results/empirical_ritz.csv",
        ),
        (
            r"bound $\sup_sR$ by $0.513$, and the same four modes restricted to the three occupied "
            r"sign cells (twelve dimensions out of $218$) by $0.474$",
            [
                ("0.513", rz.loc["low_modes_uncut", "R_sup"]),
                ("218", rz.loc["exact", "rank"] + 1),
                ("0.474", rz.loc["weighted_cells_v23", "R_sup"]),
            ],
            "results/empirical_ritz.csv",
        ),
    ]
    sides = sg["minority_sides_in_louvain_pairwise"]
    va, vb = sides["v2_A"]["per_community"], sides["v2_B"]["per_community"]
    out.append(
        (
            r"($31$ of $31$, $10$ of $10$ and one further node on the $v_A$ side; $41$ of $41$, "
            r"$21$ of $33$ and one further node on the $v_B$ side)",
            [
                ("31", va[0]["members_in_side"]),
                ("31", va[0]["community_size"]),
                ("10", va[1]["members_in_side"]),
                ("10", va[1]["community_size"]),
                ("41", vb[0]["members_in_side"]),
                ("41", vb[0]["community_size"]),
                ("21", vb[1]["members_in_side"]),
                ("33", vb[1]["community_size"]),
            ],
            "realdata_inspect/science-gallery_k2ge3.json",
        )
    )
    base = scan[(scan["status"] == "ok") & scan["flag"].isin(EXTENDED)]
    new = pd.read_csv(P2 / "scan_new.csv")
    new = new[new["status"] == "ok"]
    pn = new[["pn_v2_A", "pn_v2_B"]].min(axis=1)
    dm = new[["deg_mass_v2_A", "deg_mass_v2_B"]].min(axis=1)
    w = pd.read_csv(P2 / "weighted_summary.csv")
    tri = w[w["mode"] == "triadic"]
    p5 = tri[
        ((tri["dataset"] == "science-gallery") & (tri["min_k2"] == 1))
        | ((tri["dataset"] == "invs15") & (tri["min_k2"] == 3))
    ]
    sgw3 = w[(w["dataset"] == "science-gallery") & (w["min_k2"] == 3)]
    others = w[~((w["dataset"] == "science-gallery") & (w["min_k2"] == 3))]
    nN = new[new["N_flag"].isin(EXTENDED)]
    bN = scan[(scan["status"] == "ok") & scan["N_flag"].isin(EXTENDED)]
    sw3 = scan[(scan["dataset"] == "science-gallery") & scan["weighted"] & (scan["min_k2"] == 3)]
    src = "phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv"
    out += [
        (
            r"a median $\sin^2\theta$ above the value $0.26$ of the earlier data (P2)",
            [("0.26", base["sin2_A_B"].median())],
            src,
        ),
        (
            r"raises $\sup_sR$ in at least $90\%$ of samples wherever the unweighted core has such "
            r"a pair with $\sin^2\theta<0.5$ (P3)",
            [("90", 90.0), ("0.5", 0.5)],
            "docs/phase2/PREREGISTRATION.md",
        ),
        (
            r"above with $\sin^2\theta<0.5$",
            [("0.5", 0.5)],
            "docs/phase2/PREREGISTRATION.md",
        ),
        (
            r"None of the $16$ new settings has a non-peripheral Fiedler pair on the "
            r"mean-normalized layers: the smaller participation number of the two Fiedler vectors "
            r"is $1.0$ to $15.6$, and the smaller degree mass at most $0.29$",
            [
                ("16", len(new)),
                ("1.0", pn.min()),
                ("15.6", pn.max()),
                ("0.29", dm.max()),
            ],
            src,
        ),
        (
            r"raises $\sup_sR$ in every one of the $99$ or $100$ samples",
            [("99", p5["samples"].min()), ("100", p5["samples"].max())],
            src,
        ),
        (
            r"the weighted science-gallery core ($\sin^2\theta=0.79$) is the one weighted setting "
            r"whose $\sup_s\zeta$ is reached by at most $1\%$ of the null samples under both "
            r"normalizations, in all four weighted nulls; for the other three, $20\%$ to $100\%$ of "
            r"the samples reach it under the mean normalization and $72\%$ to $100\%$ under diag",
            [
                ("0.79", sw3["sin2_A_B"].iloc[0]),
                (
                    "1",
                    100
                    * sgw3[["frac_zeta_sup_mean_reach", "frac_zeta_sup_diag_reach"]].max().max(),
                ),
                ("20", 100 * others["frac_zeta_sup_mean_reach"].min()),
                ("100", 100 * others["frac_zeta_sup_mean_reach"].max()),
                ("72", 100 * others["frac_zeta_sup_diag_reach"].min()),
                ("100", 100 * others["frac_zeta_sup_diag_reach"].max()),
            ],
            src,
        ),
        (
            r"Over these nine, the Spearman correlation between $\sin^2\theta$ and $\sup_sR_N$ is "
            r"$0.85$ and the median $\sin^2\theta$ is $0.18$, against $0.55$ and $0.19$ over the "
            r"$28$ such settings",
            [
                ("0.85", spearmanr(nN["N_sin2_A_B"], nN["N_R_sup"])[0]),
                ("0.18", nN["N_sin2_A_B"].median()),
                ("0.55", spearmanr(bN["N_sin2_A_B"], bN["N_R_sup"])[0]),
                ("0.19", bN["N_sin2_A_B"].median()),
                ("28", len(bN)),
            ],
            src,
        ),
    ]
    assert len(nN) == 9
    assert bool((p5["frac_R_above"] == 1).all())
    return out


def section_appendix() -> list:
    """Appendix B: rounding and half-overlap point for triangles."""
    k2 = K2
    shift = [alpha_c_exact(k) - alpha_c_split(k) for k in k2]
    half = [half_overlap_alpha(k) - alpha_c_exact(k) for k in k2]
    return [
        (
            r"For triangles it lies $0$ to $0.017$ below Eq.~\eqref{eq:alphac} for the six values of $k_2$",
            [("0", min(shift)), ("0.017", max(shift))],
            "hosync.probes.threshold.alpha_c_split",
        ),
        (
            r"for triangles is $0.007$ to $0.020$ above $\alpha_c$ for the six values of $k_2$ we use",
            [("0.007", min(half)), ("0.020", max(half))],
            "hosync.probes.threshold.half_overlap_alpha",
        ),
    ]


def section_abstract() -> list:
    """Abstract and introduction."""
    d = pd.read_csv(RES / "shared_decay.csv")
    f = pd.read_csv(RES / "misaligned_fits.csv")
    return [
        (
            r"falls by $78\%$ to $93\%$ as the cross-order alignment",
            [("78", 100 * d["DeltaR"].min()), ("93", 100 * d["DeltaR"].max())],
            "results/shared_decay.csv",
        ),
        (
            r"fraction of $0.05$ to $0.20$ of the nodes, depending on $\alpha$, has changed block",
            [("0.05", f["onset_p"].min()), ("0.20", f["onset_p"].max())],
            "results/misaligned_fits.csv",
        ),
    ]


def parse_summary(path: Path) -> dict:
    """Key: value lines of a summary.md, values parsed as Python literals where possible."""
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"- (\w+): (.+)$", line)
        if m:
            key, val = m.groups()
            try:
                out[key] = eval(val, {"nan": float("nan")})  # noqa: S307
            except Exception:
                out[key] = val
    return out


def checks() -> list:
    """All traced fragments."""
    return (
        section_abstract()
        + section_cells()
        + section_threshold()
        + section_shared()
        + section_misaligned()
        + section_hetero()
        + section_eigenratio()
        + section_empirical()
        + section_appendix()
    )


def parameters() -> list:
    """Numbers that are inputs or definitions, with the reason."""
    grid = "design value of a run (grid, sample size or parameter)"
    screen = "definition of the peripheral screen"
    axis = "plotting choice"
    return [
        (
            r"$\alpha$ within $\pm0.10$ of $\alpha_c$ in steps of $0.02$, and from $\alpha_c-0.04$ to "
            r"$\alpha_c+0.06$ in steps of $0.005$",
            ["0.10", "0.02", "0.04", "0.06", "0.005"],
            grid,
        ),
        (
            r"$\alpha$ from $\alpha_c-0.10$ to $\alpha_c+0.10$, in steps of $0.005$ from "
            r"$\alpha_c-0.04$ to $\alpha_c+0.05$",
            ["0.10", "0.10", "0.005", "0.04", "0.05"],
            grid,
        ),
        (
            r"$\alpha$ from $\alpha_c-0.06$ to $\alpha_c+0.06$ in steps of $0.01$",
            ["0.06", "0.06", "0.01"],
            grid,
        ),
        (r"within $0.004$ from $\alpha_c+0.02$ to $\alpha_c+0.06$", ["0.02", "0.06"], grid),
        (
            r"between $\alpha=0.90$ and $0.98$ the triadic gap falls below the pairwise one",
            ["0.90", "0.98"],
            grid,
        ),
        (
            r"follows the line up to about $1.1\,\alpha_c$ and lies above it from $1.2\,\alpha_c$ on",
            ["1.1", "1.2"],
            grid,
        ),
        (r"$\alpha=x\,\alpha_c$ with $x=0,0.2,\dots,1$, and $\alpha=0.98$", ["0.2", "0.98"], grid),
        (r"$\alpha\le0.9\,\alpha_c$", ["0.9"], grid),
        (
            r"$\alpha\in\{0.7,0.8,0.9,0.98\}$, $k_2\in\{6,12,25\}$ and $p=0,0.05,\dots,0.5$",
            ["0.7", "0.8", "0.9", "0.98", "0.05", "0.5"],
            grid,
        ),
        (
            r"The grid step in $p$ is $0.05$, so each onset lies within $0.05$ below the value quoted",
            ["0.05", "0.05"],
            grid,
        ),
        (r"$\alpha\in\{0.8,0.9\}$, $4$ realizations", ["0.8", "0.9"], grid),
        (r"grid step $0.05$", ["0.05"], grid),
        (r"The vertical axis is linear below $0.01$ and logarithmic above", ["0.01"], axis),
        (r"the vertical axis is linear below $0.3$ and logarithmic", ["0.3"], axis),
        (r"negative-binomial (dispersion $0.5$ and $1.0$)", ["0.5", "1.0"], grid),
        (r"and negative binomial $1.0$ with independent layer degrees", ["1.0"], grid),
        (r"and at $\alpha=0.98$ the pairwise end has the smaller ratio", ["0.98"], grid),
        (r"$\bar k_1=10$ with $90\%$ of pairwise stubs in-block", ["90"], grid),
        (r"($21$ values of $\alpha$ from $0$ to $0.98$", ["0.98"], grid),
        (r"$\alpha=0.9$, $\bar k_2=12$, $N=2004$", ["0.9"], grid),
        (
            r"(measured at $\alpha=0.9$, $\bar k_2=12$, $p\in\{0,0.05,0.1,0.2,0.3,0.5\}$",
            ["0.9", "0.05", "0.1", "0.2", "0.3", "0.5"],
            grid,
        ),
        (r"in every realization with $p\ge0.05$ for every degree family", ["0.05"], grid),
        (r"uniform, Poisson and dispersion-$0.5$ families", ["0.5"], grid),
        (
            r"degree mass $\sum_iv_i^2k_i/\bar k$ (with the degrees of its own layer) below $0.5$",
            ["0.5"],
            screen,
        ),
        (r"Every realization has $G>0$ from $p=0.05$", ["0.05"], grid),
        (r"$p=0.5$, $\min_tQ$ is", ["0.5"], grid),
        (r"$\alpha\le\alpha_c-0.05$). Write", ["0.05"], grid),
    ]


def coverage(tex: str, rows: list, params: list) -> list[str]:
    """Decimal numbers and percentages in the body not covered by a check or a parameter."""
    covered = set()
    for fragment, quoted in [(f, [q for q, _ in p]) for f, p, _ in rows] + [
        (f, q) for f, q, _ in params
    ]:
        frag = squash(fragment)
        start = 0
        while (i := tex.find(frag, start)) >= 0:
            for m in NUM.finditer(frag):
                tok = m.group(0).replace("\\%", "")
                if any(tok == q.lstrip("<") or tok.lstrip("-") == q.lstrip("-<") for q in quoted):
                    covered.add(i + m.start())
            start = i + 1
    missing = []
    for m in NUM.finditer(tex):
        if m.start() not in covered:
            missing.append(f"{m.group(0)}  ...{tex[max(0, m.start() - 60) : m.end() + 20]}...")
    return missing


def main() -> int:
    """Check every fragment, the coverage, and write docs/number_trace.md."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="do not write the table")
    args = ap.parse_args()
    tex = body()
    rows, params = checks(), parameters()
    lines = [
        "# Numbers in paper/main.tex and where they come from",
        "",
        "Written by `scripts/paper_numbers.py`.",
        "",
        "| Fragment of main.tex | Quoted | Recomputed | Source | OK |",
        "|---|---|---|---|---|",
    ]
    bad = 0
    for fragment, pairs, source in rows:
        present = squash(fragment) in tex
        quoted_ok = all(q.lstrip("-<") in fragment for q, _ in pairs)
        ok = present and quoted_ok and all(agrees(q, float(v)) for q, v in pairs)
        bad += not ok
        note = "yes" if ok else ("NO: fragment not in main.tex" if not present else "NO")
        if not ok:
            print("FAIL", note, fragment[:90])
            for q, v in pairs:
                if not agrees(q, float(v)):
                    print("    ", q, float(v))
        shown = fragment.replace("|", "\\|")
        lines.append(
            f"| `{shown}` | {', '.join(q for q, _ in pairs)} | "
            f"{', '.join(f'{float(v):.5g}' for _, v in pairs)} | {source} | {note} |"
        )
    for fragment, _, _ in params:
        if squash(fragment) not in tex:
            print("PARAMETER FRAGMENT MISSING", fragment[:90])
            bad += 1
    missing = coverage(tex, rows, params)
    for m in missing:
        print("UNCOVERED", m)
    lines += [
        "",
        "## Parameters (inputs, not results)",
        "",
        "| Fragment | Numbers | Reason |",
        "|---|---|---|",
    ]
    lines += [f"| `{f}` | {', '.join(q)} | {r} |" for f, q, r in params]
    lines += [
        "",
        f"{len(rows)} traced fragments, {sum(len(p) for _, p, _ in rows)} numbers, {bad} failing; "
        f"{len(missing)} decimal numbers or percentages not covered.",
    ]
    if not args.check:
        (DOCS / "number_trace.md").write_text("\n".join(lines) + "\n")
    print(lines[-1])
    return 1 if (bad or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
