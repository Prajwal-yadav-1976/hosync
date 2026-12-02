"""Tables, numbers and figure F6 from the Phase 1 runs (results/phase1).

Writes docs/phase1/*.csv, docs/phase1/summary.md and figures/final/F5_extensions.

    python scripts/phase1_analyze.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from hosync.plotting import (
    INK2,
    MARKERS,
    SERIES,
    new_figure,
    panel_label,
    save_manuscript_and_preview,
)
from hosync.probes.rmt import tree_overlap
from hosync.probes.threshold import (
    alpha_c_binomial,
    alpha_c_exact,
    alpha_c_poisson,
    alpha_c_split,
    alpha_rq,
    half_overlap_alpha,
    split_dispersion,
)

INP = Path("results/phase1")
OUT = Path("docs/phase1")
FIGS = Path("figures/final")
SMALL = {"fontsize": 6.5, "frameon": False, "handlelength": 1.4, "labelspacing": 0.25}
EPS = 1e-9


def bulk_edge(k2: float) -> float:
    """lambda_e of B = L2 / k2."""
    return 2.0 - (1.0 + 2.0 * np.sqrt(2.0 * (k2 - 1.0))) / k2


def alpha_g(k: float, r: int) -> float:
    """Threshold of the stub-matched graph with the projected degrees of an r-uniform layer."""
    return float((1.0 + np.sqrt((r - 1) * k - 1.0)) / ((r - 1) * k))


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """x where y last crosses level from below."""
    below = np.flatnonzero(y < level)
    if len(below) == 0 or below[-1] == len(y) - 1:
        return float("nan")
    i = below[-1]
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def zero_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Zero of a linear fit of y on the points with 0.05 <= y <= 0.5, and their number."""
    sel = (y >= 0.05) & (y <= 0.5)
    if sel.sum() < 2:
        return float("nan"), int(sel.sum())
    b, a = np.polyfit(x[sel], y[sel], 1)
    return (float(-a / b) if b > 0 else float("nan")), int(sel.sum())


def intercept(n: np.ndarray, y: np.ndarray, gamma: float) -> tuple[float, float]:
    """Intercept and standard error of y = a + b n^(-gamma)."""
    x = np.asarray(n, float) ** (-gamma)
    b, a = np.polyfit(x, y, 1)
    if len(x) < 3:
        return float(a), float("nan")
    res = y - (a + b * x)
    s2 = float(res @ res) / (len(x) - 2)
    sxx = float(np.sum((x - x.mean()) ** 2))
    return float(a), float(np.sqrt(s2 * (1.0 / len(x) + x.mean() ** 2 / sxx)))


def surrogate(md: list) -> pd.DataFrame:
    """Hypergraph against the projected-degree graph."""
    d = pd.read_csv(INP / "surrogate.csv")
    d["both"] = (d["zeta_sup_mean"] > EPS) & (d["zeta_sup_diag"] > EPS)
    d["zmin"] = d[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1)
    g = d.groupby(["N", "k2", "x_index", "ensemble"], as_index=False).agg(
        reps=("rep", "count"),
        lam2_B=("lam2_B", "mean"),
        lam_e_pred=("lam_e_pred", "first"),
        slope=("zeta_endpoint_mean", "mean"),
        slope_sd=("zeta_endpoint_mean", "std"),
        slope_pred=("slope_mean_pred", "first"),
        frac_mean=("zeta_sup_mean", lambda z: float(np.mean(z > EPS))),
        frac_diag=("zeta_sup_diag", lambda z: float(np.mean(z > EPS))),
        frac_both=("both", "mean"),
        zmin=("zmin", "mean"),
    )
    g.to_csv(OUT / "surrogate.csv", index=False, float_format="%.6g")
    md += ["## Hypergraph against the projected-degree graph", ""]
    md.append(
        f"- max |mean lam2_B - lam_e| over groups: {(g.lam2_B - g.lam_e_pred).abs().max():.4f}"
    )
    md.append(f"- max |mean slope - predicted|: {(g.slope - g.slope_pred).abs().max():.4f}")
    k8 = g[g.k2 == 8]
    md.append("- k2 = 8:")
    for _, r in k8.iterrows():
        md.append(
            f"  - N {r.N}, x {r.x_index}, {r.ensemble}: slope {r.slope:.4f} "
            f"(pred {r.slope_pred:.4f}), frac mean {r.frac_mean:.2f}, "
            f"frac both {r.frac_both:.2f}, smaller sup {r.zmin:.4f}"
        )
    md += ["", g.round(4).to_string(), ""]
    return g


def eigen(md: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Initial slope on the shared set; eigenratio on both sets."""
    d = pd.read_csv(INP / "eigen.csv")
    sh = d[d["set"] == "shared"].copy()
    sh["alpha_c"] = sh["k2"].map(alpha_c_exact)
    sh["lam_e"] = sh["k2"].map(bulk_edge)
    sh["slope_pred"] = (2.0 - sh["lam_e"] - 2.0 * sh["qA2"] * sh["alpha_block"]) / sh["lam2_A"]
    low = sh[sh["alpha_block"] <= sh["alpha_c"] - 0.05]
    fd = sh.dropna(subset=["R_slope0_fd"])
    md += ["## Exact initial slope R'(0+)", ""]
    md.append(
        f"- finite-difference check, max relative difference: "
        f"{((fd.R_slope0 - fd.R_slope0_fd) / fd.R_slope0).abs().max():.2e} over {len(fd)} instances"
    )
    gm = low.groupby(["k2", "alpha_block"], as_index=False).agg(
        meas=("R_slope0", "mean"), pred=("slope_pred", "mean"), qA2=("qA2", "mean")
    )
    rel = (gm.meas - gm.pred) / gm.pred
    md.append(
        f"- alpha <= alpha_c - 0.05: mean over realizations vs prediction, relative deviation "
        f"{rel.min():.4f} to {rel.max():.4f} ({len(gm)} points)"
    )
    zeros = []
    for k2, g in sh[sh["alpha_block"] <= sh["alpha_c"] + 1e-9].groupby("k2"):
        m = g.groupby("alpha_block", as_index=False).agg(y=("R_slope0", "mean"), q=("qA2", "mean"))
        b, a = np.polyfit(m.alpha_block, m.y, 1)
        r2 = 1 - np.sum((m.y - (a + b * m.alpha_block)) ** 2) / np.sum((m.y - m.y.mean()) ** 2)
        zeros.append(
            {
                "k2": k2,
                "alpha_zero": -a / b,
                "alpha_rq": alpha_rq(k2),
                "alpha_rq_over_q2": alpha_rq(k2) / m.q.mean(),
                "r2_linear": r2,
                "points": len(m),
            }
        )
    z = pd.DataFrame(zeros)
    z["ratio_to_rq"] = z.alpha_zero / z.alpha_rq
    z["ratio_to_rq_q2"] = z.alpha_zero / z.alpha_rq_over_q2
    z.to_csv(OUT / "initial_slope.csv", index=False, float_format="%.6g")
    sh["slope_pred_gap"] = (2.0 - sh["lam2_B"] - 2.0 * sh["qA2"] * sh["alpha_block"]) / sh["lam2_A"]
    sh["uBu_dev"] = sh["uBu"] - 2.0 * (1.0 - sh["alpha_block"])
    sh["wBw"] = (sh["vA_B_vA"] - sh["qA2"] * sh["uBu"]) / (1.0 - sh["qA2"])
    low = sh[sh["alpha_block"] <= sh["alpha_c"] - 0.05]
    gm2 = low.groupby(["k2", "alpha_block"], as_index=False).agg(
        meas=("R_slope0", "mean"), pred=("slope_pred_gap", "mean")
    )
    rel2 = (gm2.meas - gm2.pred) / gm2.pred
    md.append(
        f"- same with the measured lam2(B) in place of lam_e: relative deviation "
        f"{rel2.min():.4f} to {rel2.max():.4f}"
    )
    md.append(
        f"- w'Bw (cross term folded in), alpha <= alpha_c - 0.05: mean {low.wBw.mean():.4f}, "
        f"range of group means {low.groupby(['k2', 'alpha_block']).wBw.mean().min():.4f} to "
        f"{low.groupby(['k2', 'alpha_block']).wBw.mean().max():.4f}; qA2 "
        f"{low.qA2.min():.4f} to {low.qA2.max():.4f}"
    )
    rv = pd.read_csv("results/synthetic/shared.csv")
    rv = rv[rv.grid == "coarse"][["k2", "x_index", "rep", "lam2_A", "R_sup"]]
    mg = sh.merge(rv, on=["k2", "x_index", "rep"], suffixes=("", "_rev"))
    same = (mg.lam2_A - mg.lam2_A_rev).abs().max()
    mg["ratio"] = mg.R_sup / mg.R_slope0
    below = mg[mg.alpha_block <= mg.alpha_c + 1e-9]
    rt = below.groupby(["k2", "alpha_block"], as_index=False).ratio.mean()
    rr = rt.groupby("k2").ratio.agg(["min", "max", "mean"])
    rr["spread"] = rr["max"] / rr["min"] - 1.0
    rr.to_csv(OUT / "sup_over_slope.csv", float_format="%.6g")
    md.append(
        f"- sup R / R'(0+) for alpha <= alpha_c (same instances, max |dlam2_A| {same:.1e}, "
        f"{len(mg)} merged): relative spread of the group means per k2 "
        f"{rr.spread.min():.3f} to {rr.spread.max():.3f}"
    )
    md += ["", rr.round(4).to_string(), ""]
    md += ["", z.round(4).to_string(), ""]

    md += ["## Eigenratio lambda_N / lambda_2", ""]
    sq = sh.groupby(["k2", "alpha_block"], as_index=False).agg(
        QA=("Q_A", "mean"),
        QB=("Q_B", "mean"),
        Qmin=("Q_min", "mean"),
        gain=("Q_gain", "mean"),
        frac=("Q_gain", lambda x: float(np.mean(x > 1e-9))),
    )
    md.append(
        f"- shared: Q_gain > 0 in {np.mean(sh.Q_gain > 1e-9):.3f} of {len(sh)} instances; "
        f"mean gain at alpha = 0 from {sq[sq.alpha_block == 0].gain.min():.3f} to "
        f"{sq[sq.alpha_block == 0].gain.max():.3f}"
    )
    mi = d[d["set"] == "misaligned"]
    mq = mi.groupby(["alpha_block", "k2", "p"], as_index=False).agg(
        QA=("Q_A", "mean"),
        QB=("Q_B", "mean"),
        Qmin=("Q_min", "mean"),
        gain=("Q_gain", "mean"),
        Qt=("Q_t", "mean"),
        lamN=("lamN_at_Qt", "mean"),
        lam2=("lam2_at_Qt", "mean"),
        frac=("Q_gain", lambda x: float(np.mean(x > 1e-9))),
    )
    rows = []
    for (al, k2), g in mq.groupby(["alpha_block", "k2"]):
        p0, p5 = g[g.p == 0].iloc[0], g[g.p == 0.5].iloc[0]
        rows.append(
            {
                "alpha": al,
                "k2": k2,
                "Qmin_p0": p0.Qmin,
                "Qmin_p05": p5.Qmin,
                "drop": 1 - p5.Qmin / p0.Qmin,
                "gain_p0": p0.gain,
                "gain_p05": p5.gain,
                "lam2_ratio": p5.lam2 / p0.lam2,
                "lamN_ratio": p5.lamN / p0.lamN,
            }
        )
    mt = pd.DataFrame(rows)
    mt.to_csv(OUT / "eigenratio_misaligned.csv", index=False, float_format="%.6g")
    sq.to_csv(OUT / "eigenratio_shared.csv", index=False, float_format="%.6g")
    mq.to_csv(OUT / "eigenratio_misaligned_means.csv", index=False, float_format="%.6g")
    md.append(f"- misaligned: Q_gain > 0 in {np.mean(mi.Q_gain > 1e-9):.3f} of {len(mi)} instances")
    md += ["", mt.round(4).to_string(), "", sq.round(4).to_string(), ""]
    return sh, mq


def uniform4(md: list) -> pd.DataFrame:
    """Threshold of the 4-uniform layer."""
    r = 4
    d = pd.read_csv(INP / "uniform4.csv")
    rows = []
    for (n, k), g in d.groupby(["N", "k"]):
        m = g.groupby("alpha_block", as_index=False).agg(
            ov2=("ov2", "mean"),
            ov=("ov2", lambda x: float(np.mean(np.sqrt(x)))),
            reps=("rep", "count"),
        )
        x, y = m.alpha_block.to_numpy(float), m.ov2.to_numpy(float)
        a0, pts = zero_intercept(x, y)
        rows.append(
            {
                "N": n,
                "k": k,
                "reps": int(m.reps.min()),
                "alpha_0": a0,
                "points": pts,
                "alpha_half": crossing(x, m.ov.to_numpy(float), 0.5),
            }
        )
    per = pd.DataFrame(rows)
    fits = []
    for k, g in per.groupby("k"):
        g = g.dropna(subset=["alpha_0"]).sort_values("N")
        rec = {
            "k": k,
            "alpha_c": alpha_c_exact(k, r),
            "alpha_c_split": alpha_c_split(k, r),
            "alpha_g": alpha_g(k, r),
            "binomial": alpha_c_binomial(k, r),
            "poisson": alpha_c_poisson(k, r),
            "alpha_half_tree": half_overlap_alpha(k, 0.25, r),
        }
        for gam, tag in ((1 / 3, "13"), (1 / 2, "12"), (2 / 3, "23")):
            a, se = intercept(g.N.to_numpy(), g.alpha_0.to_numpy(), gam)
            rec[f"alpha_0_inf_{tag}"], rec[f"se_{tag}"] = a, se
        h = per[(per.k == k)].dropna(subset=["alpha_half"]).sort_values("N")
        rec["alpha_half_Nmax"] = float(h.alpha_half.iloc[-1]) if len(h) else np.nan
        fits.append(rec)
    f = pd.DataFrame(fits)
    lo = f[["alpha_0_inf_13", "alpha_0_inf_12", "alpha_0_inf_23"]].min(axis=1)
    hi = f[["alpha_0_inf_13", "alpha_0_inf_12", "alpha_0_inf_23"]].max(axis=1)
    f["dev_c_lo"], f["dev_c_hi"] = lo - f.alpha_c, hi - f.alpha_c
    f["dev_split_lo"], f["dev_split_hi"] = lo - f.alpha_c_split, hi - f.alpha_c_split
    f["above_g"], f["above_binom"], f["above_pois"] = (
        lo - f.alpha_g,
        lo - f.binomial,
        lo - f.poisson,
    )
    per.to_csv(OUT / "uniform4_per_N.csv", index=False, float_format="%.6g")
    f.to_csv(OUT / "uniform4_fits.csv", index=False, float_format="%.6g")
    md += ["## 4-uniform threshold", "", f.round(4).to_string(), "", per.round(4).to_string(), ""]
    return d


def q3(md: list) -> None:
    """Three blocks against two at k2 = 9."""
    d = pd.read_csv(INP / "q3.csv")
    two = pd.read_csv("docs/final_runs/threshold_fine_per_N.csv")
    rows = []
    for n, g in d.groupby("N"):
        m = g.groupby("alpha_block", as_index=False).ov2.mean()
        a0, pts = zero_intercept(m.alpha_block.to_numpy(float), m.ov2.to_numpy(float))
        t = two[(two.k2 == 9) & (two.N == n)]
        rows.append(
            {
                "N": n,
                "alpha_0_q3": a0,
                "points": pts,
                "alpha_0_q2": float(t.alpha_0.iloc[0]) if len(t) else np.nan,
            }
        )
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "q3.csv", index=False, float_format="%.6g")
    md += ["## Three blocks, k2 = 9 (alpha_c = 1/3)", "", q.round(4).to_string(), ""]


def figure(g: pd.DataFrame, u4: pd.DataFrame, mq: pd.DataFrame) -> None:
    """F6: hypergraph against projected graph, 4-uniform overlaps, eigenratio."""
    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)
    ax = axes[0]
    kk = np.linspace(5.5, 10.5, 200)
    ax.plot(kk, 1.0 / bulk_edge(kk) - 1.0, "-", lw=0.9, color=SERIES[1])
    ax.plot(
        kk, 1.0 / (2.0 - 2.0 * np.sqrt(2.0 * kk - 1.0) / kk) - 1.0, "--", lw=0.9, color=SERIES[0]
    )
    top = g[(g.N == g.N.max()) & (g.x_index == 0)]
    for ens, color, face, label in (
        ("hypergraph", SERIES[1], SERIES[1], "hypergraph"),
        ("graph", SERIES[0], "white", "pairwise graph"),
    ):
        s = top[top.ensemble == ens]
        ax.errorbar(
            s.k2,
            s.slope,
            yerr=s.slope_sd,
            fmt="o",
            ms=3.2,
            color=color,
            mfc=face,
            capsize=1.5,
            lw=0.7,
            label=label,
        )
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(9.0, color=SERIES[1], lw=0.6, ls=":")
    ax.axvline(4 + 2 * np.sqrt(3), color=SERIES[0], lw=0.6, ls=":")
    ax.set_xlabel(r"$k_2$", fontsize=8)
    ax.set_ylabel("endpoint slope (mean normalization)", fontsize=8)
    ax.legend(loc="upper right", **SMALL)
    panel_label(ax, "(a)")
    ax = axes[1]
    nmax, nmin = int(u4.N.max()), int(u4.N.min())
    for i, k in enumerate(sorted(u4.k.unique())):
        ac = alpha_c_exact(k, 4)
        grid = np.linspace(ac - 0.1, ac + 0.1, 401)
        tree = [
            float(tree_overlap(3.0 * a * k, k, r=4, dispersion=split_dispersion(a, k)))
            for a in grid
        ]
        ax.plot(grid, tree, "-", lw=0.9, color=SERIES[i % 6])
        for n, face in ((nmax, SERIES[i % 6]), (nmin, "white")):
            m = u4[(u4.k == k) & (u4.N == n)].groupby("alpha_block").ov2.mean()
            ax.plot(m.index, m.to_numpy(), MARKERS[i % 6], ms=2.4, color=SERIES[i % 6], mfc=face)
        ax.plot([], [], "-", marker=MARKERS[i % 6], ms=2.4, color=SERIES[i % 6], label=f"{k}")
    ax.set_xlabel(r"$\alpha$ (4-uniform)", fontsize=8)
    ax.set_ylabel(r"$|\langle v,u\rangle|^2$", fontsize=8)
    ax.set_ylim(-0.04, 0.95)
    ax.legend(title=r"$k$", title_fontsize=6.5, loc="upper left", **SMALL)
    panel_label(ax, "(b)")
    ax = axes[2]
    als, ks = sorted(mq.alpha_block.unique()), sorted(mq.k2.unique())
    for al in als:
        for k2 in ks:
            s = mq[(mq.alpha_block == al) & (mq.k2 == k2)].sort_values("p")
            ax.plot(
                s.p,
                s.Qmin,
                "-",
                marker=MARKERS[ks.index(k2) % 6],
                ms=2.6,
                lw=0.7,
                color=SERIES[als.index(al) % 6],
            )
    for al in als:
        ax.plot([], [], "-", lw=2, color=SERIES[als.index(al) % 6], label=rf"$\alpha={al:g}$")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 4, 6, 10, 20]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"exchanged fraction $p$", fontsize=8)
    ax.set_ylabel(r"$\min_t\,\lambda_N/\lambda_2$", fontsize=8)
    first = ax.legend(loc="upper right", **SMALL)
    ax.add_artist(first)
    shapes = [
        ax.plot([], [], ls="none", marker=MARKERS[i % 6], ms=3, color=INK2)[0]
        for i in range(len(ks))
    ]
    ax.legend(
        shapes,
        [f"{k}" for k in ks],
        title=r"$k_2$",
        title_fontsize=6.5,
        loc="center right",
        bbox_to_anchor=(1.0, 0.52),
        **SMALL,
    )
    panel_label(ax, "(c)")
    save_manuscript_and_preview(
        fig,
        FIGS / "F5_extensions",
        "(a) Endpoint slope at the triadic end under the mean normalization against k2 for the "
        "hypergraph and for a pairwise graph with the same projected degrees, alpha = 0, "
        "N = 16128; lines 1/lambda_e - 1 for each; dotted: zero crossings. (b) 4-uniform "
        "layer: squared overlap of its Fiedler vector with the block vector; lines: hypertree "
        "formula. (c) Minimum over t of lambda_N / lambda_2 of L(t) against p, misaligned "
        "partition, N = 2016.",
    )


def main() -> None:
    """Write tables, summary and F6."""
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Phase 1 summary", ""]
    g = surrogate(md)
    _, mq = eigen(md)
    u4 = uniform4(md)
    q3(md)
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    figure(g, u4, mq)
    print("\n".join(md))


if __name__ == "__main__":
    main()
