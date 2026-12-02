"""Tables and figures from the final runs (results/final/*.csv).

    python scripts/final_analyze.py
    python scripts/final_analyze.py --inp results/final --docs docs/final_runs --figs figures/final

threshold : per (N, k2) the half-overlap point alpha_half (last upward crossing of
            the mean |<v2(B), u>| through 0.5, bootstrap sd), the zero-overlap
            intercept alpha_0 (linear fit of the mean overlap^2 for
            0.05 <= overlap^2 <= 0.5), the bulk-exit point alpha_exit (mean
            lambda2(A2) crossing 1 + 2 sqrt(2 (k2 - 1))) and the RMS deviation of
            overlap^2 from the hypertree formula above threshold; then fits
            alpha(N) = a + b N^(-1/3) per k2 as a heuristic extrapolation.
            The fits table carries the standard error of each intercept
            (five sizes, three degrees of freedom) and the intercepts for the
            exponents 1/2 and 2/3; alpha_0_points counts the grid points that
            enter each zero-overlap fit.
            alpha_c_split is the same threshold condition with the generator's
            floor/ceil in-block degrees, alpha_half_tree the alpha at which the
            hypertree squared overlap (same degrees) equals 1/4.
axis1     : per (k2, alpha) means of max_s R and max_s zeta for every convention,
            DeltaR = [R(0) - R(alpha_max)] / R(0), and the alpha of the R peak.
            axis1_decay holds R(0), R(alpha_c), the minimum of R, two half-drop
            points and the rms of R / R(0) = 1 - alpha / alpha_rq below alpha_c;
            axis1_collapse compares the half-drop points and that linear law
            across the scales alpha_rq, alpha_c and the binomial and Poisson forms.
            axis1_all_four gives, per k2, the alpha range on which every
            realization has zeta > 0 under all four conventions.
            axis1_checks holds the measured ingredients of the linear law:
            the overlap of the Fiedler vector of A with the block vector,
            u' B u - 2 (1 - alpha), and lambda2(B) minus the bulk edge.
axis2     : per (alpha_block, k2, p) mean sin^2, max_s R, the cell-Ritz and
            two-mode values and the fraction of realizations with zeta > 0
            under all four conventions; per (alpha_block, k2) the slope c of
            R = c sin^2, the cell bound against R (parameter-free R^2, mean
            ratio, count of instances with bound >= R, and the least-squares
            line R = a + b bound with its R^2), the smallest grid p with
            zeta > 0 under all four in every realization, and zeta at p = 0.5.
            axis2_pooled repeats the cell-bound statistics over all instances.
fine      : when threshold_fine.csv or axis1_fine.csv (final_runs.py --parts
            threshold_fine axis1_fine) are in --inp, the same threshold tables
            on the fine grid (threshold_fine_per_N, threshold_fine_fits), the
            Axis 1 decay tables on the merged main and fine grids
            (axis1_fine_means, axis1_fine_decay, axis1_fine_collapse) and the
            endpoint test of sup_s zeta > 0 (axis1_fine_endpoint).
paper     : F4 (degree heterogeneity) and F5 (empirical cores) are drawn by
            paper_figures.py from the tables committed under --paper-docs
            (docs/axis3, docs/sym_nullspace, docs/realdata_*); they need no run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hosync.observables import VARIANTS
from hosync.plotting import (
    GRID,
    INK,
    INK2,
    MARKERS,
    SERIES,
    new_figure,
    panel_label,
    save_manuscript_and_preview,
)
from hosync.probes.rmt import bulk_edges, tree_overlap
from hosync.probes.threshold import (
    alpha_c_binomial,
    alpha_c_exact,
    alpha_c_poisson,
    alpha_c_split,
    alpha_rq,
    half_overlap_alpha,
    split_dispersion,
)
from paper_figures import draw_all

N_BOOT = 400
CONV = (
    "Homogeneous degrees, k1 = 10, k1_in = 9. A = L1 / k1, B = L2 / k2 (norm mean); norm "
    "diag uses L2 / (2 k2). Budgets: sumB (sigma1 = 1 - s, sigma2 = s) and driveA "
    "(sigma1 k1 = 1 - s, sigma2 k2 = s)."
)


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """x where y last crosses level from below (linear interpolation).

    NaN when the crossing is not bracketed by the grid: y never below level (the
    crossing lies left of the grid) or still below level at the last point.
    """
    below = np.flatnonzero(y < level)
    if len(below) == 0:
        return float("nan")
    i = below[-1]
    if i == len(y) - 1:
        return float("nan")
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def zero_intercept(x: np.ndarray, y: np.ndarray) -> float:
    """alpha where a linear fit of y (restricted to 0.05..0.5) reaches zero."""
    sel = (y >= 0.05) & (y <= 0.5)
    if sel.sum() < 2:
        return float("nan")
    b, a = np.polyfit(x[sel], y[sel], 1)
    return float(-a / b) if b > 0 else float("nan")


def zero_intercept_points(y: np.ndarray) -> int:
    """Number of grid points that enter the zero_intercept fit."""
    return int(((y >= 0.05) & (y <= 0.5)).sum())


def intercept_fit(n: np.ndarray, y: np.ndarray, exponent: float) -> tuple[float, float, float]:
    """Intercept, its standard error and the slope of y = a + b n^(-exponent)."""
    x = np.asarray(n, dtype=float) ** (-exponent)
    b, a = np.polyfit(x, y, 1)
    if len(x) < 3:
        return float(a), float("nan"), float(b)
    res = y - (a + b * x)
    s2 = float(res @ res) / (len(x) - 2)
    sxx = float(np.sum((x - x.mean()) ** 2))
    se = np.sqrt(s2 * (1.0 / len(x) + x.mean() ** 2 / sxx))
    return float(a), float(se), float(b)


def threshold_tables(
    t: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (N, k2) threshold estimates, and per k2 the N -> infinity fits."""
    t = t.copy()
    t["ov2"] = t["ov_B_u2"] ** 2
    t["disp"] = t["m_var"] / t["m_mean"].where(t["m_mean"] > 0)
    t["ov2_tree"] = [
        float(tree_overlap(2.0 * m, k, dispersion=d if np.isfinite(d) else 0.0))
        for m, k, d in zip(t["m_mean"], t["k2"], t["disp"], strict=True)
    ]
    rows = []
    for (n, k2), g in t.groupby(["N", "k2"]):
        groups = [(a, s) for a, s in g.groupby("alpha_block")]
        xs = np.array([a for a, _ in groups])
        ov = np.array([s["ov_B_u2"].mean() for _, s in groups])
        ov2 = np.array([s["ov2"].mean() for _, s in groups])
        lam = np.array([s["lam2_A2"].mean() for _, s in groups])
        boots = []
        for _ in range(N_BOOT):
            yb = np.array(
                [np.mean(rng.choice(s["ov_B_u2"].to_numpy(), size=len(s))) for _, s in groups]
            )
            boots.append(crossing(xs, yb, 0.5))
        boots = np.array(boots)
        above = g[g["ov2_tree"] > 0]
        rows.append(
            {
                "N": n,
                "k2": k2,
                "reps": int(g["rep"].nunique()),
                "alpha_c_closed_form": alpha_c_exact(k2),
                "alpha_c_split": alpha_c_split(k2),
                "alpha_half_tree": half_overlap_alpha(k2),
                "alpha_half": crossing(xs, ov, 0.5),
                "alpha_half_sd": float(np.nanstd(boots))
                if np.isfinite(boots).sum() > 1
                else np.nan,
                "alpha_0": zero_intercept(xs, ov2),
                "alpha_0_points": zero_intercept_points(ov2),
                "alpha_exit": crossing(xs, lam, bulk_edges(k2)[1]),
                "ov2_rms_vs_tree": float(np.sqrt(np.mean((above["ov2"] - above["ov2_tree"]) ** 2)))
                if len(above)
                else np.nan,
            }
        )
    per_n = pd.DataFrame(rows)
    fits = []
    for k2, g in per_n.groupby("k2"):
        rec = {
            "k2": k2,
            "alpha_c_closed_form": alpha_c_exact(k2),
            "alpha_c_split": alpha_c_split(k2),
            "alpha_half_tree": half_overlap_alpha(k2),
            "alpha_c_binomial": alpha_c_binomial(k2),
            "alpha_c_poisson": alpha_c_poisson(k2),
        }
        for col in ("alpha_half", "alpha_0", "alpha_exit"):
            s = g[np.isfinite(g[col])]
            if len(s) >= 3:
                n, y = s["N"].to_numpy(float), s[col].to_numpy(float)
                a, se, b = intercept_fit(n, y, 1.0 / 3.0)
                rec[f"{col}_inf"] = a
                rec[f"{col}_inf_se"] = se
                rec[f"{col}_slope"] = b
                rec[f"{col}_largestN"] = float(s.loc[s["N"].idxmax(), col])
                rec[f"{col}_inf_exp12"] = intercept_fit(n, y, 1.0 / 2.0)[0]
                rec[f"{col}_inf_exp23"] = intercept_fit(n, y, 2.0 / 3.0)[0]
            else:
                for tag in ("inf", "inf_se", "slope", "largestN", "inf_exp12", "inf_exp23"):
                    rec[f"{col}_{tag}"] = np.nan
        fits.append(rec)
    return per_n, pd.DataFrame(fits)


def axis1_tables(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (k2, alpha) means, and per (k2, variant) contrasts."""
    cols = [f"R_max_{v}" for v in VARIANTS] + [f"zeta_max_{v}" for v in VARIANTS]
    a = a.copy()
    a["zeta_pos_all"] = (a[[f"zeta_max_{v}" for v in VARIANTS]] > 0).all(axis=1)
    a["zeta_min4"] = a[[f"zeta_max_{v}" for v in VARIANTS]].min(axis=1)
    grouped = a.groupby(["k2", "alpha_block"])
    means = grouped[cols + ["zeta_pos_all", "ov_B_u2", "zeta_min4"]].mean().reset_index()
    means["zeta_min4_lowest"] = grouped["zeta_min4"].min().to_numpy()
    rows = []
    for k2, g in means.groupby("k2"):
        g = g.sort_values("alpha_block")
        for v in VARIANTS:
            r0 = float(g[f"R_max_{v}"].iloc[0])
            r1 = float(g[f"R_max_{v}"].iloc[-1])
            peak = g.loc[g[f"R_max_{v}"].idxmax()]
            rows.append(
                {
                    "k2": k2,
                    "variant": v,
                    "R_alpha0": r0,
                    "R_alpha_high": r1,
                    "alpha_high": float(g["alpha_block"].iloc[-1]),
                    "DeltaR": (r0 - r1) / r0,
                    "R_peak": float(peak[f"R_max_{v}"]),
                    "alpha_at_R_peak": float(peak["alpha_block"]),
                    "alpha_c_closed_form": alpha_c_exact(k2),
                    "zeta_max_over_alpha": float(g[f"zeta_max_{v}"].max()),
                    "zeta_min_over_alpha": float(g[f"zeta_max_{v}"].min()),
                }
            )
    return means, pd.DataFrame(rows)


def axis1_all_four(means: pd.DataFrame) -> pd.DataFrame:
    """Per k2, the alpha range on which every realization has zeta > 0 under all four.

    zeta_min4 is the smallest of the four max_s zeta of one realization; the table
    gives its mean at alpha = 0 and at the end of the range, the fraction of
    realizations that still qualify one grid step later, and the largest mean
    zeta_min4 on the grid (the closest approach when the range is empty).
    """
    rows = []
    for k2, g in means.groupby("k2"):
        g = g.sort_values("alpha_block").reset_index(drop=True)
        full = (g["zeta_pos_all"] >= 1.0 - 1e-12).to_numpy()
        n_full = int(np.argmin(full)) if not full.all() else len(full)
        top = g.loc[g["zeta_min4"].idxmax()]
        rec = {
            "k2": k2,
            "alpha_points_all_four": n_full,
            "alpha_last_all_four": float(g["alpha_block"].iloc[n_full - 1]) if n_full else np.nan,
            "zeta_min4_alpha0": float(g["zeta_min4"].iloc[0]),
            "zeta_min4_at_last": float(g["zeta_min4"].iloc[n_full - 1]) if n_full else np.nan,
            "zeta_min4_lowest_at_last": float(g["zeta_min4_lowest"].iloc[n_full - 1])
            if n_full
            else np.nan,
            "fraction_one_step_later": float(g["zeta_pos_all"].iloc[n_full])
            if n_full < len(g)
            else np.nan,
            "zeta_min4_largest": float(top["zeta_min4"]),
            "alpha_at_zeta_min4_largest": float(top["alpha_block"]),
            "fraction_all_four_anywhere_max": float(g["zeta_pos_all"].max()),
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def axis1_checks(a: pd.DataFrame, margin: float = 0.05) -> pd.DataFrame:
    """Per k2, the three ingredients of the linear law, measured on the instances.

    ov_A_u1 is the overlap of the Fiedler vector of A with the pairwise block vector;
    rq_dev is u' B u - 2 (1 - alpha) for the triadic block vector u (all alpha);
    lam2B_minus_edge is lambda2(B) - [2 - (1 + 2 sqrt(2 (k2 - 1))) / k2] over the
    instances with alpha <= alpha_c - margin.
    """
    rows = []
    for k2, g in a.groupby("k2"):
        dev = g["rq_B_u2"] - 2.0 * (1.0 - g["alpha_block"])
        low = g[g["alpha_block"] <= alpha_c_exact(k2) - margin]
        gap = low["lam2_B"] - (2.0 - bulk_edges(k2)[1] / k2)
        rows.append(
            {
                "k2": k2,
                "instances": int(len(g)),
                "ov_A_u1_min": float(g["ov_A_u1"].min()),
                "ov_A_u1_max": float(g["ov_A_u1"].max()),
                "lam2_A_mean": float(g["lam2_A"].mean()),
                "rq_dev_mean": float(dev.mean()),
                "rq_dev_sd": float(dev.std(ddof=1)),
                "instances_below": int(len(low)),
                "lam2B_minus_edge_mean": float(gap.mean()),
                "lam2B_minus_edge_min": float(gap.min()),
                "lam2B_minus_edge_max": float(gap.max()),
            }
        )
    return pd.DataFrame(rows)


SCALES = {
    "alpha_rq": alpha_rq,
    "alpha_c_closed_form": alpha_c_exact,
    "alpha_c_binomial": alpha_c_binomial,
    "alpha_c_poisson": alpha_c_poisson,
}


def first_below(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """x where y first drops below level (linear interpolation), NaN if it never does."""
    idx = np.flatnonzero(y < level)
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    i = int(idx[0])
    return float(x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))


def cv_percent(x: np.ndarray) -> float:
    """Coefficient of variation in percent (sample standard deviation)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(100.0 * x.std(ddof=1) / x.mean())


def axis1_decay(means: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How max_s R falls with alpha: per (k2, variant) and, per variant, against each scale.

    half_raw is where R first falls below R(0) / 2, half_floor where it first falls
    below the midpoint of R(0) and R at the largest alpha. linear_rms is the rms of
    R / R(0) - (1 - alpha / alpha_rq) over the grid points with alpha <= alpha_c.
    The second table holds, for every scale, the spread of the two half-drop points
    across k2 and the rms of R / R(0) = 1 - alpha / (c scale) at c = 1 and at the best c.
    """
    rows, pts = [], []
    for k2, g in means.groupby("k2"):
        g = g.sort_values("alpha_block")
        x = g["alpha_block"].to_numpy(float)
        ac = alpha_c_exact(k2)
        sel = x <= ac
        for v in VARIANTS:
            y = g[f"R_max_{v}"].to_numpy(float)
            rows.append(
                {
                    "k2": k2,
                    "variant": v,
                    "alpha_c_closed_form": ac,
                    "alpha_rq": alpha_rq(k2),
                    "R_alpha0": float(y[0]),
                    "alpha_at_R_max": float(x[int(y.argmax())]),
                    "R_at_alpha_c": float(np.interp(ac, x, y)),
                    "R_min": float(y.min()),
                    "alpha_at_R_min": float(x[int(y.argmin())]),
                    "R_alpha_high": float(y[-1]),
                    "half_raw": first_below(x, y, 0.5 * y[0]),
                    "half_floor": first_below(x, y, 0.5 * (y[0] + y[-1])),
                    "points_below_alpha_c": int(sel.sum()),
                    "linear_rms": float(
                        np.sqrt(np.mean((y[sel] / y[0] - (1.0 - x[sel] / alpha_rq(k2))) ** 2))
                    ),
                }
            )
            pts += [(v, k2, a, r) for a, r in zip(x[sel], y[sel] / y[0], strict=True)]
    decay = pd.DataFrame(rows)
    pts = pd.DataFrame(pts, columns=["variant", "k2", "alpha", "ratio"])
    cs = np.linspace(0.3, 3.0, 2701)
    out = []
    for v in VARIANTS:
        d, q = decay[decay["variant"] == v], pts[pts["variant"] == v]
        for name, f in SCALES.items():
            sc = d["k2"].map(f).to_numpy(float)
            u = (q["alpha"] / q["k2"].map(f)).to_numpy(float)
            r = q["ratio"].to_numpy(float)
            rms = np.array([np.sqrt(np.mean((r - (1.0 - u / c)) ** 2)) for c in cs])
            hr, hf = d["half_raw"].to_numpy(float) / sc, d["half_floor"].to_numpy(float) / sc
            out.append(
                {
                    "variant": v,
                    "scale": name,
                    "half_raw_ratio_min": float(hr.min()),
                    "half_raw_ratio_max": float(hr.max()),
                    "half_raw_cv_percent": cv_percent(hr),
                    "half_floor_ratio_min": float(hf.min()),
                    "half_floor_ratio_max": float(hf.max()),
                    "half_floor_cv_percent": cv_percent(hf),
                    "linear_points": int(len(q)),
                    "linear_rms_c1": float(np.sqrt(np.mean((r - (1.0 - u)) ** 2))),
                    "linear_best_c": float(cs[int(rms.argmin())]),
                    "linear_rms_best_c": float(rms.min()),
                }
            )
    return decay, pd.DataFrame(out)


def cell_bound_stats(y: np.ndarray, z: np.ndarray) -> dict:
    """How the four-cell Ritz value z compares with the residual y, instance by instance.

    R2_cell_bound_vs_R treats z as a predictor of y with no fitted parameter
    (1 - sum (y - z)^2 / sum (y - mean y)^2); the reg_ columns are the ordinary
    least-squares line y = intercept + slope z and its coefficient of determination.
    """
    slope, intercept = np.polyfit(z, y, 1)
    tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "instances": int(len(y)),
        "bound_ge_R_count": int(np.sum(z >= y)),
        "bound_minus_R_min": float(np.min(z - y)),
        "R2_cell_bound_vs_R": float(1.0 - np.sum((y - z) ** 2) / tot),
        "cell_over_R_mean": float(np.mean(z[y > 0.05] / y[y > 0.05])),
        "reg_slope": float(slope),
        "reg_intercept": float(intercept),
        "reg_R2": float(1.0 - np.sum((y - intercept - slope * z) ** 2) / tot),
    }


def axis2_tables(b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per (alpha, k2, p) means, per (alpha, k2) fits, and the cell bound pooled over all.

    min_p_all_realizations_zeta_pos is the smallest p of the grid at which every
    realization has zeta > 0 under all four conventions; p_grid_step is the grid
    spacing, so the true onset lies within one step below it.
    """
    b = b.copy()
    b["zeta_pos_all"] = (b[[f"zeta_max_{v}" for v in VARIANTS]] > 0).all(axis=1)
    b["zeta_min4"] = b[[f"zeta_max_{v}" for v in VARIANTS]].min(axis=1)
    cols = ["sin2_A_B", "R_max_cell_ritz", "R_max_two_mode", "zeta_pos_all"]
    cols += [f"R_max_{v}" for v in VARIANTS] + [f"zeta_max_{v}" for v in VARIANTS]
    grouped = b.groupby(["alpha_block", "k2", "p"])
    means = grouped[cols + ["zeta_min4"]].mean().reset_index()
    means["zeta_min4_lowest"] = grouped["zeta_min4"].min().to_numpy()
    rows = []
    for (al, k2), g in b.groupby(["alpha_block", "k2"]):
        x, y = g["sin2_A_B"].to_numpy(), g["R_max_sumB_mean"].to_numpy()
        c = float(x @ y / (x @ x))
        r2 = 1.0 - np.sum((y - c * x) ** 2) / np.sum((y - y.mean()) ** 2)
        cell = cell_bound_stats(y, g["R_max_cell_ritz"].to_numpy())
        gm = means[(means["alpha_block"] == al) & (means["k2"] == k2)].sort_values("p")
        ps = gm["p"].to_numpy(float)
        full = np.flatnonzero(gm["zeta_pos_all"].to_numpy() >= 1.0 - 1e-12)
        first = int(full[0]) if len(full) else -1
        rec = {
            "alpha_block": al,
            "k2": k2,
            "slope_R_vs_sin2": c,
            "R2_linear": float(r2),
            "R2_cell_bound_vs_R": cell["R2_cell_bound_vs_R"],
            "cell_over_R_mean": cell["cell_over_R_mean"],
            "min_p_all_realizations_zeta_pos": float(ps[first]) if first >= 0 else np.nan,
            "zeta_pos_at_p0": float(gm["zeta_pos_all"].iloc[0]),
            "R_max_at_p_half": float(gm["R_max_sumB_mean"].iloc[-1]),
            "p_grid_step": float(np.min(np.diff(ps))) if len(ps) > 1 else np.nan,
            "fraction_one_step_below_min_p": float(gm["zeta_pos_all"].iloc[first - 1])
            if first > 0
            else np.nan,
        }
        rec.update({k: cell[k] for k in ("bound_ge_R_count", "bound_minus_R_min")})
        rec.update({k: cell[k] for k in ("reg_slope", "reg_intercept", "reg_R2")})
        for v in VARIANTS:
            rec[f"zeta_max_{v}_at_p_half"] = float(gm[f"zeta_max_{v}"].iloc[-1])
        rows.append(rec)
    pooled = cell_bound_stats(b["R_max_sumB_mean"].to_numpy(), b["R_max_cell_ritz"].to_numpy())
    return means, pd.DataFrame(rows), pd.DataFrame([pooled])


def endpoint_table(f: pd.DataFrame) -> pd.DataFrame:
    """Per (k2, alpha / alpha_c): how the grid maximum of zeta compares with the endpoint test.

    endpoint_pos_<norm> is the fraction of realizations with zeta_endpoint_<norm> > 0
    (sup over 0 < s < 1 of zeta is positive, see hosync.observables.endpoint_slope);
    grid_pos_<norm> the fraction with max over the s grid of zeta > 0 under both
    budgets of that normalization; all_four_endpoint the fraction passing both norms.
    """
    f = f.copy()
    for norm in ("mean", "diag"):
        f[f"endpoint_pos_{norm}"] = f[f"zeta_endpoint_{norm}"] > 0
        f[f"grid_pos_{norm}"] = (f[[f"zeta_max_{b}_{norm}" for b in ("sumB", "driveA")]] > 0).all(
            axis=1
        )
    f["all_four_endpoint"] = f["endpoint_pos_mean"] & f["endpoint_pos_diag"]
    f["all_four_grid"] = f["grid_pos_mean"] & f["grid_pos_diag"]
    cols = ["zeta_endpoint_mean", "zeta_endpoint_diag", "endpoint_pos_mean", "endpoint_pos_diag"]
    cols += ["grid_pos_mean", "grid_pos_diag", "all_four_endpoint", "all_four_grid"]
    g = f.groupby(["k2", "alpha_over_alpha_c"])
    out = g[cols].mean().reset_index()
    out.insert(2, "alpha_block", g["alpha_block"].mean().to_numpy())
    out.insert(3, "reps", g["rep"].nunique().to_numpy())
    return out


def fine_tables(inp: Path, a: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Tables from the optional fine-grid parts; empty when their CSVs are absent.

    threshold_fine.csv goes through threshold_tables unchanged. axis1_fine.csv is
    merged with the main Axis 1 instances of the same N, so that R(0) and the value
    at the largest alpha come from the main grid, and then through axis1_tables and
    axis1_decay; the endpoint columns give endpoint_table.
    """
    out: dict[str, pd.DataFrame] = {}
    path = inp / "threshold_fine.csv"
    if path.exists():
        per_n, fits = threshold_tables(pd.read_csv(path), rng)
        out["threshold_fine_per_N"], out["threshold_fine_fits"] = per_n, fits
    path = inp / "axis1_fine.csv"
    if path.exists():
        f = pd.read_csv(path)
        both = pd.concat([a[a["N"].isin(f["N"].unique())], f], ignore_index=True)
        means, _ = axis1_tables(both)
        reps = both.groupby(["k2", "alpha_block"])["rep"].nunique().to_numpy()
        means.insert(2, "reps", reps)
        decay, collapse = axis1_decay(means)
        out["axis1_fine_means"] = means
        out["axis1_fine_decay"], out["axis1_fine_collapse"] = decay, collapse
        out["axis1_fine_endpoint"] = endpoint_table(f)
    return out


def to_md(df: pd.DataFrame) -> str:
    """Plain markdown table, three decimals."""
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join(
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |"
        for r in df.itertuples(index=False)
    )
    return head + body


def figures(t, per_n, a_means, b_all, b_means, figs: Path) -> None:
    """F1 (threshold), F2 (shared partition) and F3 (misaligned partition).

    Each figure is written as a PDF without caption for the manuscript and as a
    PNG preview that carries the caption (conventions, N, realizations).
    """
    a_info = f"N = {a_means.attrs['N']}, {a_means.attrs['reps']} realizations per point"
    b_info = f"N = {int(b_all['N'].max())}, {int(b_all['rep'].nunique())} realizations per point"
    small = {"fontsize": 6.5, "frameon": False, "handlelength": 1.4, "labelspacing": 0.25}
    ks_all = sorted(per_n["k2"].unique())

    fig, axes = new_figure(2, width=3.5, height=2.7)
    ax = axes[0]
    ov2 = t.assign(ov2=t["ov_B_u2"] ** 2).groupby(["N", "k2", "alpha_block"])["ov2"].mean()
    n_lo, n_hi = int(t["N"].min()), int(t["N"].max())
    for i, k2 in enumerate(ks_all):
        ac = alpha_c_exact(k2)
        grid = np.linspace(ac - 0.1, ac + 0.1, 401)
        tree = [
            float(tree_overlap(2.0 * a * k2, k2, dispersion=split_dispersion(a, k2))) for a in grid
        ]
        ax.plot(grid, tree, "-", lw=0.9, color=SERIES[i % 6])
        hi, lo = ov2[n_hi][k2], ov2[n_lo][k2]
        ax.plot(hi.index, hi.to_numpy(), MARKERS[i % 6], ms=3.2, color=SERIES[i % 6])
        ax.plot(lo.index, lo.to_numpy(), MARKERS[i % 6], ms=3.2, mfc="white", color=SERIES[i % 6])
        ax.plot([], [], "-", marker=MARKERS[i % 6], ms=3.2, color=SERIES[i % 6], label=f"{k2}")
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"squared overlap $|\langle v_B,u\rangle|^2$", fontsize=8)
    ax.set_ylim(-0.04, 0.95)
    ax.legend(
        title=r"$k_2$", title_fontsize=6.5, ncol=6, loc="upper center", columnspacing=0.8, **small
    )
    panel_label(ax, "(a)")
    ax = axes[1]
    for i, (_, g) in enumerate(per_n.groupby("k2")):
        x = g["N"].to_numpy(float) ** (-1.0 / 3.0)
        ax.errorbar(
            x,
            g["alpha_half"] - g["alpha_half_tree"],
            yerr=g["alpha_half_sd"],
            fmt=MARKERS[i % 6],
            color=SERIES[i % 6],
            ms=3.2,
            capsize=1.5,
            lw=0.7,
        )
        ax.plot(
            x,
            g["alpha_0"] - g["alpha_c_split"],
            MARKERS[i % 6],
            mfc="white",
            color=SERIES[i % 6],
            ms=3.2,
        )
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel(r"$N^{-1/3}$", fontsize=8)
    ax.set_ylabel(r"measured $-$ predicted $\alpha$", fontsize=8)
    panel_label(ax, "(b)")
    reps = ", ".join(
        f"{int(r)} at N = {int(n)}" for n, r in per_n.groupby("N")["reps"].first().items()
    )
    save_manuscript_and_preview(
        fig,
        figs / "F1_threshold",
        "Triadic layer alone, B = L2 / k2 (no budget enters). (a) Squared overlap of the Fiedler "
        f"vector of B with the block vector against alpha at N = {n_hi} (filled) and N = {n_lo} "
        "(open); lines are the hypertree formula with the generator's floor/ceil in-block "
        "degrees. (b) Half-overlap point minus the alpha at which that formula gives 1/4 "
        "(filled, bootstrap sd) and zero-overlap intercept minus alpha_c_split (open), against "
        f"N^(-1/3), a heuristic axis. Realizations: {reps}. Homogeneous degrees, k2 as in the "
        "legend.",
    )

    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)
    ax = axes[0]
    for i, (k2, g) in enumerate(a_means.groupby("k2")):
        x, y = g["alpha_block"].to_numpy(float), g["R_max_sumB_mean"].to_numpy(float)
        ax.plot(
            x, y, "-", marker=MARKERS[i % 6], ms=2.6, lw=0.8, color=SERIES[i % 6], label=f"{k2}"
        )
        ac = alpha_c_exact(k2)
        ax.plot([ac], [np.interp(ac, x, y)], "|", ms=9, mew=1.2, color=SERIES[i % 6])
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"$\max_s R$", fontsize=8)
    ax.legend(title=r"$k_2$", title_fontsize=6.5, ncol=2, **small)
    panel_label(ax, "(a)")
    ax = axes[1]
    ratios = [alpha_c_exact(k2) / alpha_rq(k2) for k2 in sorted(a_means["k2"].unique())]
    ax.axvspan(min(ratios), max(ratios), color=GRID, lw=0)
    for i, (k2, g) in enumerate(a_means.groupby("k2")):
        x = g["alpha_block"].to_numpy(float) / alpha_rq(k2)
        y = g["R_max_sumB_mean"].to_numpy(float)
        ax.plot(x, y / y[0], MARKERS[i % 6], ms=2.6, color=SERIES[i % 6])
    ax.plot([0.0, 1.0], [1.0, 0.0], "--", lw=0.9, color=INK)
    ax.set_xlim(-0.05, 2.0)
    ax.set_xlabel(r"$\alpha/\alpha_{\mathrm{rq}}$", fontsize=8)
    ax.set_ylabel(r"$\max_s R\,/\,\max_s R\,(\alpha=0)$", fontsize=8)
    panel_label(ax, "(b)")
    ax = axes[2]
    for i, (_, g) in enumerate(a_means.groupby("k2")):
        ax.plot(
            g["alpha_block"],
            g["zeta_min4"],
            "-",
            marker=MARKERS[i % 6],
            ms=2.6,
            lw=0.8,
            color=SERIES[i % 6],
        )
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"smallest of the four $\max_s\zeta$", fontsize=8)
    panel_label(ax, "(c)")
    save_manuscript_and_preview(
        fig,
        figs / "F2_shared_partition",
        f"Shared partition, {a_info}; max over the grid s = 0.1, ..., 0.9. (a) max_s R against "
        "alpha, budget sumB, normalization mean; the tick on each curve marks alpha_c (closed "
        "form). (b) The same data divided by its value at alpha = 0, against alpha / alpha_rq "
        "with alpha_rq = [1 + 2 sqrt(2 (k2 - 1))] / (2 k2); dashed line 1 - alpha / alpha_rq, "
        "no fitted parameter; the band is the range of alpha_c / alpha_rq over k2. (c) Mean "
        "over realizations of the smallest max_s zeta among the four conventions (budgets "
        "sumB and driveA, normalizations mean and diag). " + CONV,
    )

    fig, axes = new_figure(2, width=3.5, height=2.7)
    ks = sorted(b_all["k2"].unique())
    als = sorted(b_all["alpha_block"].unique())
    ax = axes[0]
    for al in als:
        for k2 in ks:
            g = b_means[(b_means["alpha_block"] == al) & (b_means["k2"] == k2)]
            c, m = SERIES[als.index(al) % 6], MARKERS[ks.index(k2) % 6]
            ax.plot(g["sin2_A_B"], g["R_max_sumB_mean"], m, ms=3.0, color=c)
            ax.plot(g["sin2_A_B"], g["R_max_cell_ritz"], m, ms=3.0, mfc="white", color=c, mew=0.6)
    for al in als:
        ax.plot([], [], "-", lw=2, color=SERIES[als.index(al) % 6], label=rf"$\alpha={al:g}$")
    for k2 in ks:
        ax.plot([], [], MARKERS[ks.index(k2) % 6], ms=3.0, color=INK2, label=rf"$k_2={k2}$")
    ax.set_xlabel(r"$\sin^2\theta$", fontsize=8)
    ax.set_ylabel(r"$\max_s R$", fontsize=8)
    ax.legend(loc="upper left", **small)
    panel_label(ax, "(a)")
    ax = axes[1]
    for al in als:
        for k2 in ks:
            g = b_means[(b_means["alpha_block"] == al) & (b_means["k2"] == k2)]
            c, m = SERIES[als.index(al) % 6], MARKERS[ks.index(k2) % 6]
            ax.plot(g["p"], g["zeta_min4"], "-", marker=m, ms=3.0, lw=0.7, color=c)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"swapped fraction $p$", fontsize=8)
    ax.set_ylabel(r"smallest of the four $\max_s\zeta$", fontsize=8)
    panel_label(ax, "(b)")
    save_manuscript_and_preview(
        fig,
        figs / "F3_misalignment",
        f"Misaligned partition, {b_info}; max over the grid s = 0.1, ..., 0.9; colour alpha, "
        "marker k2. (a) max_s R (filled) and the four-cell Ritz bound (open) against sin^2 "
        "theta between the Fiedler vectors of A and B; budget sumB, normalization mean. (b) "
        "Mean over realizations of the smallest max_s zeta among the four conventions "
        "(budgets sumB and driveA, normalizations mean and diag) against the swapped fraction "
        "p (grid step 0.05); the axis is linear between -0.1 and 0.1 and logarithmic outside. "
        + CONV,
    )


def main() -> None:
    """Read, tabulate, plot."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/final")
    ap.add_argument("--docs", default="docs/final_runs")
    ap.add_argument("--figs", default="figures/final")
    ap.add_argument("--paper-docs", default=str(Path(__file__).resolve().parents[1] / "docs"))
    args = ap.parse_args()
    inp, docs, figs = Path(args.inp), Path(args.docs), Path(args.figs)
    docs.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    t = pd.read_csv(inp / "threshold.csv")
    a = pd.read_csv(inp / "axis1.csv")
    b = pd.read_csv(inp / "axis2.csv")
    per_n, fits = threshold_tables(t, rng)
    a_means, a_con = axis1_tables(a)
    a_means.attrs.update(N=int(a["N"].max()), reps=int(a["rep"].nunique()))
    a_decay, a_collapse = axis1_decay(a_means)
    a_four = axis1_all_four(a_means)
    a_checks = axis1_checks(a)
    b_means, b_fit, b_pool = axis2_tables(b)
    fine = fine_tables(inp, a, rng)
    for name, df in (
        ("threshold_per_N", per_n),
        ("threshold_fits", fits),
        ("axis1_means", a_means),
        ("axis1_contrast", a_con),
        ("axis1_decay", a_decay),
        ("axis1_collapse", a_collapse),
        ("axis1_all_four", a_four),
        ("axis1_checks", a_checks),
        ("axis2_means", b_means),
        ("axis2_fits", b_fit),
        ("axis2_pooled", b_pool),
        *fine.items(),
    ):
        df.to_csv(docs / f"{name}.csv", index=False, float_format="%.5g")
    figures(t, per_n, a_means, b, b_means, figs)
    draw_all(Path(args.paper_docs), figs)
    text = "\n\n".join(
        [
            "# Final runs",
            f"Inputs: {inp} (threshold {len(t)}, axis1 {len(a)}, axis2 {len(b)} instances). {CONV}",
            "## Threshold: per N and k2",
            to_md(per_n),
            "## Threshold: fits alpha(N) = a + b N^(-1/3) (heuristic extrapolation)",
            to_md(fits),
            "## Axis 1 contrasts",
            to_md(a_con),
            "## Axis 1 decay of max_s R with alpha",
            to_md(a_decay),
            "## Axis 1 half-drop points and the linear law against candidate scales",
            to_md(a_collapse),
            "## Axis 1 range of alpha with zeta > 0 under all four conventions",
            to_md(a_four),
            "## Axis 1 ingredients of the linear law",
            to_md(a_checks),
            "## Axis 2 per (alpha, k2)",
            to_md(b_fit),
            "## Axis 2 four-cell bound against the residual, all instances pooled",
            to_md(b_pool),
        ]
    )
    for name, df in fine.items():
        text += f"\n\n## Fine grid: {name}\n\n" + to_md(df)
    (docs / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
