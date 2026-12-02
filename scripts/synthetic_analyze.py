"""Tables, numbers and figures F2 to F4 from the synthetic runs (results/synthetic).

Writes docs/results/*.csv and docs/results/summary.md (every number the
manuscript quotes from these runs) and figures/final/F2_shared_partition,
F3_misalignment and F4_heterogeneity (PDF for the manuscript, PNG preview).

    python scripts/synthetic_analyze.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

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
from hosync.probes.threshold import alpha_c_exact, alpha_rq

EPS = 1e-9
FAMILIES = (
    ("hom", "comono"),
    ("uni2", "comono"),
    ("poi", "comono"),
    ("nb0.5", "comono"),
    ("nb1.0", "comono"),
    ("nb1.0", "indep"),
)
FAMILY_LABELS = ("hom.", "unif.", "Pois.", "NB\n0.5", "NB\n1.0", "NB 1.0\nindep.")
SMALL = {"fontsize": 6.5, "frameon": False, "handlelength": 1.4, "labelspacing": 0.25}


def bulk_edge(k2: float) -> float:
    """lambda_e = 2 - (1 + 2 sqrt(2 (k2 - 1))) / k2, the bulk edge of B = L2 / k2."""
    return 2.0 - (1.0 + 2.0 * np.sqrt(2.0 * (k2 - 1.0))) / k2


def rng_str(a, b, nd=3) -> str:
    """'a to b' with nd decimals."""
    return f"{a:.{nd}f} to {b:.{nd}f}"


def superdiffusive(df: pd.DataFrame) -> pd.Series:
    """sup zeta > 0 under both normalizations."""
    return (df["zeta_sup_mean"] > EPS) & (df["zeta_sup_diag"] > EPS)


def check_against_original(sh: pd.DataFrame, mis: pd.DataFrame, raw: Path) -> dict:
    """Largest deviation of regenerated layer gaps from the original runs."""
    out = {}
    pairs = (
        ("coarse", "axis1.csv", ["k2", "x_index", "rep"]),
        ("fine", "axis1_fine.csv", ["k2", "x_index", "rep"]),
    )
    for grid, name, keys in pairs:
        old = pd.read_csv(raw / name)
        new = sh[sh["grid"] == grid]
        m = new.merge(old, on=keys, suffixes=("", "_old"))
        out[f"shared_{grid}_n"] = len(m)
        out[f"shared_{grid}_max_dev"] = float(
            max(
                (m["lam2_A"] - m["lam2_A_old"]).abs().max(),
                (m["lam2_B"] - m["lam2_B_old"]).abs().max(),
            )
        )
        for v in ("sumB_mean", "sumB_diag", "driveA_mean", "driveA_diag"):
            out[f"shared_{grid}_min_R_sup_minus_grid_{v}"] = float(
                (m["R_sup"] - m[f"R_max_{v}"]).min()
            )
        out[f"shared_{grid}_R_gain_rel_max"] = float(
            ((m["R_sup"] - m["R_max_sumB_mean"]) / m["R_max_sumB_mean"]).max()
        )
    old = pd.read_csv(raw / "axis2.csv")
    m = mis.merge(old, on=["k2", "alpha_block", "x_index", "rep"], suffixes=("", "_old"))
    out["mis_n"] = len(m)
    out["mis_max_dev"] = float(
        max(
            (m["lam2_A"] - m["lam2_A_old"]).abs().max(), (m["lam2_B"] - m["lam2_B_old"]).abs().max()
        )
    )
    out["mis_R_gain_rel_max"] = float(
        ((m["R_sup"] - m["R_max_sumB_mean"]) / m["R_max_sumB_mean"]).max()
    )
    return out


def shared_tables(sh: pd.DataFrame) -> dict:
    """Every Sec. IV A number from the shared-partition runs."""
    res: dict = {}
    co = sh[sh["grid"] == "coarse"]
    fi = sh[sh["grid"] == "fine"]
    cm = co.groupby(["k2", "alpha_block"], as_index=False).mean(numeric_only=True)
    rows = []
    pts = []
    for k2, g in cm.groupby("k2"):
        g = g.sort_values("alpha_block")
        x, y = g["alpha_block"].to_numpy(float), g["R_sup"].to_numpy(float)
        ac, aq = alpha_c_exact(k2), alpha_rq(k2)
        sel = x <= ac + 1e-12
        lin = y[sel] / y[0] - (1.0 - x[sel] / aq)
        fg = (
            fi[fi["k2"] == k2].groupby("alpha_over_alpha_c", as_index=False).mean(numeric_only=True)
        )
        fsel = fg["alpha_over_alpha_c"] <= 1.0 + 1e-9
        fx = fg.loc[fsel, "alpha_block"].to_numpy(float)
        fy = fg.loc[fsel, "R_sup"].to_numpy(float) / y[0]
        above = fg[(fg["alpha_over_alpha_c"] >= 1.2 - 1e-9)]
        above_dev = above["R_sup"].to_numpy(float) / y[0] - (
            1.0 - above["alpha_block"].to_numpy(float) / aq
        )
        r_ac = fg.loc[np.isclose(fg["alpha_over_alpha_c"], 1.0), "R_sup"]
        rows.append(
            {
                "k2": k2,
                "alpha_c": ac,
                "alpha_rq": aq,
                "R_alpha0": y[0],
                "R_at_alpha_c": float(r_ac.iloc[0]) if len(r_ac) else np.nan,
                "R_min": y.min(),
                "alpha_at_R_min": x[int(y.argmin())],
                "R_alpha098": y[-1],
                "rise_factor": y[-1] / y.min(),
                "DeltaR": (y[0] - y[-1]) / y[0],
                "coarse_points": int(sel.sum()),
                "coarse_rms": float(np.sqrt(np.mean(lin**2))),
                "above_mean_dev_1.2_1.3": float(above_dev.mean()) if len(above_dev) else np.nan,
            }
        )
        pts += [(k2, a, r, "coarse") for a, r in zip(x[sel], y[sel] / y[0], strict=True)]
        pts += [(k2, a, r, "fine") for a, r in zip(fx, fy, strict=True)]
    dec = pd.DataFrame(rows)
    pts = pd.DataFrame(pts, columns=["k2", "alpha", "ratio", "grid"])
    pts["pred"] = 1.0 - pts["alpha"] / pts["k2"].map(alpha_rq)
    pts["dev"] = pts["ratio"] - pts["pred"]
    res["decay"] = dec
    res["linear_points_coarse"] = int((pts["grid"] == "coarse").sum())
    res["linear_rms_coarse"] = float(np.sqrt(np.mean(pts.loc[pts["grid"] == "coarse", "dev"] ** 2)))
    res["linear_points_all"] = len(pts)
    res["linear_rms_all"] = float(np.sqrt(np.mean(pts["dev"] ** 2)))
    res["linear_maxdev_all"] = float(pts["dev"].abs().max())
    cs = np.linspace(0.8, 1.2, 4001)
    u = (pts["alpha"] / pts["k2"].map(alpha_rq)).to_numpy(float)
    rms = [np.sqrt(np.mean((pts["ratio"] - (1.0 - u / c)) ** 2)) for c in cs]
    res["linear_best_c"] = float(cs[int(np.argmin(rms))])
    up = (pts["alpha"] * np.sqrt(2.0 * pts["k2"])).to_numpy(float)
    fs = np.linspace(1.5, 3.0, 3001)
    rp = [np.sqrt(np.mean((pts["ratio"] - (1.0 - up / f)) ** 2)) for f in fs]
    res["poisson_factor"] = float(fs[int(np.argmin(rp))])
    res["poisson_rms"] = float(np.min(rp))
    res["linear_points_table"] = pts

    rq = sh.assign(dev=sh["rq_B_u2"] - 2.0 * (1.0 - sh["alpha_block"]))
    res["rq_mean_dev_max"] = float(rq.groupby(["k2", "alpha_block"])["dev"].mean().abs().max())
    sd = rq.groupby(["k2", "alpha_block"])["dev"].std()
    res["rq_sd_range"] = (float(sd.min()), float(sd.max()))
    low = sh[sh["alpha_block"] <= sh["k2"].map(alpha_c_exact) - 0.05]
    res["bulk_edge_maxdev"] = float((low["lam2_B"] - low["k2"].map(bulk_edge)).abs().max())
    res["ov_A_u1_range"] = (float(sh["ov_A_u1"].min()), float(sh["ov_A_u1"].max()))

    sh = sh.assign(sd=superdiffusive(sh), zmin=sh[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1))
    sd_tab = (
        sh.groupby(["k2", "grid", "alpha_block"], as_index=False)
        .agg(
            alpha_over_alpha_c=("alpha_over_alpha_c", "first"),
            frac_sd=("sd", "mean"),
            zmin_mean=("zmin", "mean"),
            reps=("rep", "count"),
            frac_sd_mean=("zeta_sup_mean", lambda z: float(np.mean(z > EPS))),
            frac_sd_diag=("zeta_sup_diag", lambda z: float(np.mean(z > EPS))),
        )
        .sort_values(["k2", "alpha_block"])
    )
    res["superdiffusion_table"] = sd_tab
    onset = []
    for k2, g in sd_tab.groupby("k2"):
        g = g.sort_values("alpha_block")
        full = g[g["frac_sd"] == 1.0]
        last_full = np.nan
        for _, r in g.iterrows():
            if r["frac_sd"] == 1.0:
                last_full = r["alpha_block"]
            else:
                break
        nxt = g[g["alpha_block"] > (last_full if np.isfinite(last_full) else -1)].head(1)
        onset.append(
            {
                "k2": k2,
                "alpha_c": alpha_c_exact(k2),
                "all_reps_up_to_alpha": last_full,
                "all_reps_up_to_ratio": last_full / alpha_c_exact(k2)
                if np.isfinite(last_full)
                else np.nan,
                "next_alpha": float(nxt["alpha_block"].iloc[0]) if len(nxt) else np.nan,
                "next_frac": float(nxt["frac_sd"].iloc[0]) if len(nxt) else np.nan,
                "any_instance": int(sh[(sh["k2"] == k2)]["sd"].sum()),
                "zmin_alpha0": float(g.loc[g["alpha_block"] == 0, "zmin_mean"].iloc[0]),
                "zmin_last_full": float(g.loc[g["alpha_block"] == last_full, "zmin_mean"].iloc[0])
                if np.isfinite(last_full)
                else np.nan,
                "n_full_points": len(full),
            }
        )
    res["superdiffusion_onset"] = pd.DataFrame(onset)
    big = sh[np.abs(sh["zeta_endpoint_mean"]) > 1e-3]
    res["endpoint_agree_mean"] = float(
        np.mean((big["zeta_endpoint_mean"] > 0) == (big["zeta_sup_mean"] > EPS))
    )
    big = sh[np.abs(sh["zeta_endpoint_diag"]) > 1e-3]
    res["endpoint_agree_diag"] = float(
        np.mean((big["zeta_endpoint_diag"] > 0) == (big["zeta_sup_diag"] > EPS))
    )
    res["endpoint_disagree_count"] = int(
        ((sh["zeta_endpoint_mean"] > 0) != (sh["zeta_sup_mean"] > EPS)).sum()
        + ((sh["zeta_endpoint_diag"] > 0) != (sh["zeta_sup_diag"] > EPS)).sum()
    )
    low = sh[(sh["grid"] == "fine") & (sh["alpha_over_alpha_c"] <= 0.9 + 1e-9)]
    ep = (
        low.groupby(["k2", "alpha_block"])
        .agg(m=("zeta_endpoint_mean", "mean"), d=("zeta_endpoint_diag", "mean"))
        .reset_index()
    )
    ep["pm"] = 1.0 / ep["k2"].map(bulk_edge) - 1.0
    ep["pd"] = 1.0 / (0.5 * ep["k2"].map(bulk_edge)) - 1.0
    res["endpoint_maxdev"] = float(
        max((ep["m"] - ep["pm"]).abs().max(), (ep["d"] - ep["pd"]).abs().max())
    )
    pooled = ep.groupby("k2").agg(
        m=("m", "mean"), d=("d", "mean"), pm=("pm", "first"), pd=("pd", "first")
    )
    res["endpoint_pooled_maxdev"] = float(
        max((pooled["m"] - pooled["pm"]).abs().max(), (pooled["d"] - pooled["pd"]).abs().max())
    )
    res["endpoint_maxdev_mean_only"] = float((ep["m"] - ep["pm"]).abs().max())
    k9 = low[low["k2"] == 9]
    res["k9_endpoint_pos_frac"] = float(np.mean(k9["zeta_endpoint_mean"] > 0))
    res["k9_endpoint_range"] = (
        float(k9["zeta_endpoint_mean"].min()),
        float(k9["zeta_endpoint_mean"].max()),
    )
    res["n_instances"] = len(sh)
    res["evals_median"] = float(sh["lam2_evals"].median())
    return res


def misaligned_tables(mis: pd.DataFrame) -> dict:
    """Every Sec. III A and IV B number from the misaligned runs."""
    res: dict = {}
    mis = mis.assign(
        sd=superdiffusive(mis), zmin=mis[["zeta_sup_mean", "zeta_sup_diag"]].min(axis=1)
    )
    rows = []
    for (al, k2), g in mis.groupby(["alpha_block", "k2"]):
        x, y, c = (
            g["sin2_A_B"].to_numpy(float),
            g["R_sup"].to_numpy(float),
            g["R_sup_cell_ritz"].to_numpy(float),
        )
        slope = float(x @ y / (x @ x))
        ss_res = float(np.sum((y - slope * x) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        b1, b0 = np.polyfit(y, c, 1)
        lsq = np.polyfit(c, y, 1)
        fit = np.polyval(lsq, c)
        r2_line = 1 - np.sum((y - fit) ** 2) / ss_tot
        r2_unfit = 1 - np.sum((y - c) ** 2) / ss_tot
        gm = g.groupby("p").mean(numeric_only=True)
        fr = g.groupby("p")["sd"].mean()
        onset = np.nan
        for p in sorted(fr.index):
            if fr.loc[p:].min() == 1.0:
                onset = p
                break
        rows.append(
            {
                "alpha": al,
                "k2": k2,
                "slope": slope,
                "r2_prop": 1 - ss_res / ss_tot,
                "sin2_p0": float(gm.loc[0.0, "sin2_A_B"]),
                "R_p05": float(gm.loc[0.5, "R_sup"]),
                "zmean_p05": float(gm.loc[0.5, "zeta_sup_mean"]),
                "zdiag_p05": float(gm.loc[0.5, "zeta_sup_diag"]),
                "cell_min_gap": float((c - y).min()),
                "cell_over_mean_pct": float(100 * np.mean((c - y) / y)),
                "cell_line_slope": float(lsq[0]),
                "cell_line_intercept": float(lsq[1]),
                "cell_line_r2": float(r2_line),
                "cell_unfit_r2": float(r2_unfit),
                "onset_p": onset,
                "frac_sd_p0": float(fr.loc[0.0]),
                "frac_sd_before_onset": float(fr.loc[round(onset - 0.05, 2)])
                if np.isfinite(onset) and onset > 0
                else np.nan,
            }
        )
    tab = pd.DataFrame(rows)
    res["table"] = tab
    y, c = mis["R_sup"].to_numpy(float), mis["R_sup_cell_ritz"].to_numpy(float)
    lsq = np.polyfit(c, y, 1)
    ss_tot = np.sum((y - y.mean()) ** 2)
    res["cell_pooled_slope"] = float(lsq[0])
    res["cell_pooled_r2"] = float(1 - np.sum((y - np.polyval(lsq, c)) ** 2) / ss_tot)
    res["cell_pooled_unfit_r2"] = float(1 - np.sum((y - c) ** 2) / ss_tot)
    res["cell_min_gap"] = float((c - y).min())
    res["n_instances"] = len(mis)
    a9 = mis[(mis["alpha_block"] == 0.9) & (mis["k2"] == 12) & (mis["p"] == 0.5)]
    res["a09_k12_p05"] = (
        float(a9["zeta_sup_mean"].mean()),
        float(a9["zeta_sup_diag"].mean()),
        float(a9["R_sup"].mean()),
    )
    res["mean_table"] = mis.groupby(["alpha_block", "k2", "p"], as_index=False).agg(
        sin2=("sin2_A_B", "mean"),
        R_sup=("R_sup", "mean"),
        R_cell=("R_sup_cell_ritz", "mean"),
        zmin=("zmin", "mean"),
        frac_sd=("sd", "mean"),
        reps=("rep", "count"),
    )
    return res


def robust_tables(rn: pd.DataFrame, rk: pd.DataFrame, rm: pd.DataFrame, sh: pd.DataFrame) -> dict:
    """Linear law and misalignment law at other sizes and pairwise parameters."""
    res: dict = {}
    rows = []
    both = pd.concat([rn.assign(src="robust_N"), rk.assign(src="robust_k1")])
    for (n, k1, kin), g in both.groupby(["N", "k1", "k1_in"]):
        devs, dr, r0s = [], [], []
        for k2, h in g.groupby("k2"):
            m = h.groupby("x_index", as_index=False).mean(numeric_only=True).sort_values("x_index")
            r0 = float(m.loc[m["x_index"] == 0, "R_sup"].iloc[0])
            r98 = float(m.loc[m["x_index"] == 6, "R_sup"].iloc[0])
            sel = m[m["x_index"] <= 5]
            devs += list(sel["R_sup"] / r0 - (1.0 - sel["alpha_block"] / alpha_rq(k2)))
            dr.append((r0 - r98) / r0)
            r0s.append(r0)
        sdf = g.assign(sd=superdiffusive(g))
        rows.append(
            {
                "N": n,
                "k1": k1,
                "k1_in": kin,
                "pairwise_detectable": bool((kin - 1) ** 2 > k1 - 1),
                "points": len(devs),
                "linear_rms": float(np.sqrt(np.mean(np.square(devs)))),
                "linear_maxdev": float(np.max(np.abs(devs))),
                "DeltaR_min": float(min(dr)),
                "DeltaR_max": float(max(dr)),
                "R0_min": float(min(r0s)),
                "R0_max": float(max(r0s)),
                "ov_A_u1_min": float(g["ov_A_u1"].min()),
                "ov_A_u1_max": float(g["ov_A_u1"].max()),
                "frac_sd_k4_x0": float(sdf[(sdf["k2"] == 4) & (sdf["x_index"] == 0)]["sd"].mean()),
                "frac_sd_k2ge9": float(sdf[sdf["k2"] >= 9]["sd"].mean()),
            }
        )
    res["linear"] = pd.DataFrame(rows)
    mrows = []
    for (k1, kin, al), g in rm.groupby(["k1", "k1_in", "alpha_block"]):
        x, y = g["sin2_A_B"].to_numpy(float), g["R_sup"].to_numpy(float)
        slope = float(x @ y / (x @ x))
        r2 = 1 - np.sum((y - slope * x) ** 2) / np.sum((y - y.mean()) ** 2)
        fr = g.assign(sd=superdiffusive(g)).groupby("p")["sd"].mean()
        onset = np.nan
        for p in sorted(fr.index):
            if fr.loc[p:].min() == 1.0:
                onset = p
                break
        mrows.append(
            {
                "k1": k1,
                "k1_in": kin,
                "alpha": al,
                "slope": slope,
                "r2_prop": float(r2),
                "onset_p": onset,
                "R_p05": float(g[g["p"] == 0.5]["R_sup"].mean()),
            }
        )
    res["misaligned"] = pd.DataFrame(mrows)
    return res


def hetero_tables(he: pd.DataFrame) -> dict:
    """Sec. IV C numbers under mean normalization and under N(s)."""
    res: dict = {}
    he = he[he["status"] == "ok"].copy()
    he["fam"] = he["spec"] + " " + he["coupling"]
    a = he[he["part"] == "A"]
    b = he[he["part"] == "B"]
    per = []
    for spec, coup in FAMILIES:
        for n in (996, 2004):
            g = a[
                (a["spec"] == spec)
                & (a["coupling"] == coup)
                & (a["N"] == n)
                & (a["k2_target"] == 12)
            ]
            per.append(
                {
                    "spec": spec,
                    "coupling": coup,
                    "N": n,
                    "instances": len(g),
                    "frac_peripheral_mean": float((g["flag"] == "peripheral").mean()),
                    "frac_peripheral_N": float((g["N_flag"] == "peripheral").mean()),
                }
            )
    res["peripheral"] = pd.DataFrame(per)
    con = []
    for spec, coup in FAMILIES:
        for n in (996, 2004):
            for k2 in (6, 12):
                g = a[
                    (a["spec"] == spec)
                    & (a["coupling"] == coup)
                    & (a["N"] == n)
                    & (a["k2_target"] == k2)
                ]
                m = g.groupby("alpha_block").mean(numeric_only=True)
                if 0.0 not in m.index or 0.98 not in m.index:
                    continue
                con.append(
                    {
                        "spec": spec,
                        "coupling": coup,
                        "N": n,
                        "k2": k2,
                        "DeltaR_mean": float(
                            (m.loc[0.0, "R_sup"] - m.loc[0.98, "R_sup"]) / m.loc[0.0, "R_sup"]
                        ),
                        "DeltaR_N": float(
                            (m.loc[0.0, "N_R_sup"] - m.loc[0.98, "N_R_sup"]) / m.loc[0.0, "N_R_sup"]
                        ),
                    }
                )
    res["contrast"] = pd.DataFrame(con)
    pb = b.groupby(["spec", "coupling", "N", "p"], as_index=False).agg(
        R_mean=("R_sup", "mean"),
        R_N=("N_R_sup", "mean"),
        zN=("N_zeta_sup", "mean"),
        zmean=("zeta_sup_mean", "mean"),
        zdiag=("zeta_sup_diag", "mean"),
        frac_sdN=("N_zeta_sup", lambda z: float(np.mean(z > EPS))),
        frac_sd_md=("zeta_sup_mean", lambda z: float(np.mean(z > EPS))),
        frac_periph_N=("N_flag", lambda f: float(np.mean(f == "peripheral"))),
        reps=("rep", "count"),
    )
    md = b.assign(sd=superdiffusive(b)).groupby(["spec", "coupling", "N", "p"])["sd"].mean()
    pb = pb.merge(md.rename("frac_sd_mean_diag").reset_index(), on=["spec", "coupling", "N", "p"])
    res["partB"] = pb
    res["zero_mode_max"] = float(he["N_zero_mode_residual"].max())
    res["R_N_min"] = float(he["N_R_min"].min())
    res["R_N_min_by_coupling"] = he.groupby("coupling")["N_R_min"].min().to_dict()
    res["frac_R_N_neg"] = float(np.mean(he["N_R_min"] < -1e-9))
    res["peaks_max"] = int(max(he["N_R_grid_peaks"].max(), he["N_zeta_grid_peaks"].max()))
    res["frac_multi_peak"] = float(
        np.mean((he["N_R_grid_peaks"] > 1) | (he["N_zeta_grid_peaks"] > 1))
    )
    res["n_ok"] = len(he)
    res["corr_k1_k2"] = he.groupby("fam")["corr_k1_k2"].mean().to_dict()
    res["ground_cos"] = he.groupby("fam")["ground_cos"].agg(["min", "max"]).to_dict("index")
    return res


def figures(sh, mis_res, het, figs: Path) -> None:
    """F2, F3 and F4."""
    co = sh[sh["grid"] == "coarse"]
    cm = co.groupby(["k2", "alpha_block"], as_index=False).mean(numeric_only=True)
    reps = int(co.groupby(["k2", "alpha_block"])["rep"].count().min())
    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)
    ax = axes[0]
    for i, (k2, g) in enumerate(cm.groupby("k2")):
        x, y = g["alpha_block"].to_numpy(float), g["R_sup"].to_numpy(float)
        ax.plot(
            x, y, "-", marker=MARKERS[i % 6], ms=2.6, lw=0.8, color=SERIES[i % 6], label=f"{k2}"
        )
        ac = alpha_c_exact(k2)
        ax.plot([ac], [np.interp(ac, x, y)], "|", ms=9, mew=1.2, color=SERIES[i % 6])
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"$\sup_s R$", fontsize=8)
    ax.legend(title=r"$k_2$", title_fontsize=6.5, ncol=2, **SMALL)
    panel_label(ax, "(a)")
    ax = axes[1]
    ratios = [alpha_c_exact(k) / alpha_rq(k) for k in sorted(cm["k2"].unique())]
    ax.axvspan(min(ratios), max(ratios), color=GRID, lw=0)
    for i, (k2, g) in enumerate(cm.groupby("k2")):
        y = g["R_sup"].to_numpy(float)
        ax.plot(
            g["alpha_block"] / alpha_rq(k2), y / y[0], MARKERS[i % 6], ms=2.6, color=SERIES[i % 6]
        )
    ax.plot([0.0, 1.0], [1.0, 0.0], "--", lw=0.9, color=INK)
    ax.set_xlim(-0.05, 2.0)
    ax.set_xlabel(r"$\alpha/\alpha_{\mathrm{rq}}$", fontsize=8)
    ax.set_ylabel(r"$\sup_s R\,/\,\sup_s R\,(\alpha=0)$", fontsize=8)
    panel_label(ax, "(b)")
    ax = axes[2]
    tab = (
        sh.assign(emin=sh[["zeta_endpoint_mean", "zeta_endpoint_diag"]].min(axis=1))
        .groupby(["k2", "alpha_over_alpha_c"], as_index=False)["emin"]
        .mean()
    )
    for i, (_, g) in enumerate(tab.groupby("k2")):
        g = g[g["alpha_over_alpha_c"] <= 2.0].sort_values("alpha_over_alpha_c")
        ax.plot(
            g["alpha_over_alpha_c"],
            g["emin"],
            "-",
            marker=MARKERS[i % 6],
            ms=2.0,
            lw=0.7,
            color=SERIES[i % 6],
        )
    ax.axhline(0.0, color=INK2, lw=0.6)
    ax.axvline(1.0, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel(r"$\alpha/\alpha_c$", fontsize=8)
    ax.set_ylabel("smaller endpoint slope (mean, diag)", fontsize=8)
    panel_label(ax, "(c)")
    save_manuscript_and_preview(
        fig,
        figs / "F2_shared_partition",
        f"Shared partition, N = 4032, {reps} realizations per point; exact supremum over s. "
        "(a) sup_s R against alpha (the same in all four conventions); tick: alpha_c. "
        "(b) Divided by the value at alpha = 0, against alpha / alpha_rq; "
        "dashed: 1 - alpha / alpha_rq, no fitted "
        "parameter; band: "
        "range of alpha_c / alpha_rq over k2. (c) Mean over realizations of the smaller of the two "
        "endpoint slopes (Appendix A) against alpha / alpha_c; in each instance it is positive iff "
        "sup_s zeta > 0 under both normalizations.",
    )

    mt = mis_res["mean_table"]
    ks = sorted(mt["k2"].unique())
    als = sorted(mt["alpha_block"].unique())
    fig, axes = new_figure(2, width=3.5, height=2.7)
    ax = axes[0]
    for al in als:
        for k2 in ks:
            g = mt[(mt["alpha_block"] == al) & (mt["k2"] == k2)]
            c, m = SERIES[als.index(al) % 6], MARKERS[ks.index(k2) % 6]
            ax.plot(g["sin2"], g["R_sup"], m, ms=3.0, color=c)
            ax.plot(g["sin2"], g["R_cell"], m, ms=3.0, mfc="white", color=c, mew=0.6)
    for al in als:
        ax.plot([], [], "-", lw=2, color=SERIES[als.index(al) % 6], label=rf"$\alpha={al:g}$")
    for k2 in ks:
        ax.plot([], [], MARKERS[ks.index(k2) % 6], ms=3.0, color=INK2, label=rf"$k_2={k2}$")
    ax.set_xlabel(r"$\sin^2\theta$", fontsize=8)
    ax.set_ylabel(r"$\sup_s R$", fontsize=8)
    ax.legend(loc="upper left", **SMALL)
    panel_label(ax, "(a)")
    ax = axes[1]
    for al in als:
        for k2 in ks:
            g = mt[(mt["alpha_block"] == al) & (mt["k2"] == k2)]
            c, m = SERIES[als.index(al) % 6], MARKERS[ks.index(k2) % 6]
            ax.plot(g["p"], g["zmin"], "-", marker=m, ms=3.0, lw=0.7, color=c)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(-0.002, None)
    ax.set_xlabel(r"exchanged fraction $p$", fontsize=8)
    ax.set_ylabel(r"smaller of $\sup_s\zeta$ (mean, diag)", fontsize=8)
    panel_label(ax, "(b)")
    save_manuscript_and_preview(
        fig,
        figs / "F3_misalignment",
        "Misaligned partition, N = 2016, 8 realizations per point; exact supremum over s; colour "
        "alpha, marker k2. (a) sup_s R (filled) and the exact supremum of the four-cell Ritz bound "
        "(open) against sin^2 theta. (b) Mean over realizations of the smaller of sup_s zeta under "
        "the two normalizations against p; linear below 0.01, logarithmic above.",
    )

    if het is None:
        return
    per, pb = het["peripheral"], het["partB"]
    x = np.arange(len(FAMILIES))
    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)
    ax = axes[0]
    for col, marker, color, label in (
        ("frac_peripheral_mean", "o", SERIES[1], "mean"),
        ("frac_peripheral_N", "s", SERIES[0], "degree-normalized"),
    ):
        for n, face in ((2004, color), (996, "white")):
            y = [
                float(
                    per[(per["spec"] == s) & (per["coupling"] == c) & (per["N"] == n)][col].iloc[0]
                )
                for s, c in FAMILIES
            ]
            ax.plot(x, y, "-", marker=marker, ms=3.4, lw=0.7, color=color, mfc=face)
        ax.plot([], [], marker=marker, ls="-", lw=0.7, ms=3.4, color=color, label=label)
    ax.set_xticks(x, FAMILY_LABELS, fontsize=6.0)
    ax.set_ylim(-0.04, 1.0)
    ax.set_ylabel("fraction with peripheral Fiedler pair", fontsize=8)
    ax.legend(loc="upper left", **SMALL)
    panel_label(ax, "(a)")
    for j, (col, ylab) in enumerate((("R", r"$\sup_s R$"), ("z", r"$\sup_s\zeta$"))):
        ax = axes[1 + j]
        for i, (spec, coup) in enumerate(FAMILIES):
            g = pb[(pb["spec"] == spec) & (pb["coupling"] == coup) & (pb["N"] == 2004)].sort_values(
                "p"
            )
            c, m = SERIES[i % 6], MARKERS[i % 6]
            if col == "R":
                ax.plot(g["p"], g["R_mean"], "--", marker=m, ms=3.0, lw=0.7, color=c, mfc="white")
                ax.plot(g["p"], g["R_N"], "-", marker=m, ms=3.0, lw=0.7, color=c)
            else:
                ax.plot(g["p"], g["zmean"], "--", marker=m, ms=3.0, lw=0.7, color=c, mfc="white")
                ax.plot(g["p"], g["zN"], "-", marker=m, ms=3.0, lw=0.7, color=c)
            ax.plot(
                [],
                [],
                "-",
                marker=m,
                ms=3.0,
                lw=0.7,
                color=c,
                label=FAMILY_LABELS[i].replace("\n", " "),
            )
        ax.set_xlabel(r"exchanged fraction $p$", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        if j == 0:
            ax.legend(loc="upper left", **{**SMALL, "fontsize": 6.0})
        panel_label(ax, "(b)" if j == 0 else "(c)")
    save_manuscript_and_preview(
        fig,
        figs / "F4_heterogeneity",
        "Degree heterogeneity, mean k1 = 10 (90% in-block), minimum degree 3. (a) Fraction of "
        "shared-partition instances at mean k2 = 12 whose Fiedler pair is peripheral: "
        "mean-normalized "
        "layers (circles) and degree-normalized layers (squares); filled N = 2004, open N = 996. "
        "(b) "
        "sup_s R and (c) sup_s zeta against p at alpha = 0.9, mean k2 = 12, N = 2004: mean "
        "normalization "
        "(dashed, open) and the random-walk normalized mixture N(s) (solid, filled).",
    )


def to_md(df: pd.DataFrame) -> str:
    """Markdown table with 4 significant digits."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append(
            "| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |"
        )
    return "\n".join(out)


def main() -> None:
    """Write tables, summary.md and figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/synthetic")
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--figs", default="figures/final")
    ap.add_argument("--raw", default="docs/final_runs/raw")
    args = ap.parse_args()
    inp, out, figs = Path(args.inp), Path(args.out), Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    sh = pd.read_csv(inp / "shared.csv")
    mis = pd.read_csv(inp / "misaligned.csv")
    md = ["# Synthetic runs: summary", ""]
    chk = check_against_original(sh, mis, Path(args.raw))
    md += ["## Regenerated instances against the original runs", ""]
    md += [f"- {k}: {v:.3g}" if isinstance(v, float) else f"- {k}: {v}" for k, v in chk.items()]
    s = shared_tables(sh)
    s["decay"].to_csv(out / "shared_decay.csv", index=False, float_format="%.6g")
    s["superdiffusion_table"].to_csv(
        out / "shared_superdiffusion.csv", index=False, float_format="%.6g"
    )
    s["superdiffusion_onset"].to_csv(out / "shared_onset.csv", index=False, float_format="%.6g")
    s["linear_points_table"].to_csv(
        out / "shared_linear_points.csv", index=False, float_format="%.6g"
    )
    md += ["", "## Shared partition", ""]
    for k, v in s.items():
        if not isinstance(v, pd.DataFrame):
            md.append(f"- {k}: {v}")
    md += ["", to_md(s["decay"]), "", to_md(s["superdiffusion_onset"])]
    m = misaligned_tables(mis)
    m["table"].to_csv(out / "misaligned_fits.csv", index=False, float_format="%.6g")
    m["mean_table"].to_csv(out / "misaligned_means.csv", index=False, float_format="%.6g")
    md += ["", "## Misaligned partition", ""]
    for k, v in m.items():
        if not isinstance(v, pd.DataFrame):
            md.append(f"- {k}: {v}")
    md += ["", to_md(m["table"])]
    paths = [inp / f"{p}.csv" for p in ("robust_N", "robust_k1", "robust_mis")]
    if all(p.exists() for p in paths):
        r = robust_tables(*(pd.read_csv(p) for p in paths), sh)
        r["linear"].to_csv(out / "robust_linear.csv", index=False, float_format="%.6g")
        r["misaligned"].to_csv(out / "robust_misaligned.csv", index=False, float_format="%.6g")
        md += ["", "## Robustness", "", to_md(r["linear"]), "", to_md(r["misaligned"])]
    het = None
    if (inp / "hetero.csv").exists():
        het = hetero_tables(pd.read_csv(inp / "hetero.csv"))
        het["peripheral"].to_csv(out / "hetero_peripheral.csv", index=False, float_format="%.6g")
        het["contrast"].to_csv(out / "hetero_contrast.csv", index=False, float_format="%.6g")
        het["partB"].to_csv(out / "hetero_partB.csv", index=False, float_format="%.6g")
        md += ["", "## Heterogeneity", ""]
        for k, v in het.items():
            if not isinstance(v, pd.DataFrame):
                md.append(f"- {k}: {v}")
        md += ["", to_md(het["peripheral"]), "", to_md(het["contrast"]), "", to_md(het["partB"])]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    figures(sh, m, het, figs)
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()


def figure_f1(raw: Path, final_docs: Path, control: Path, figs: Path) -> dict:
    """F1 with a third panel: the projected-graph control against the hypergraph."""
    from hosync.probes.rmt import tree_overlap
    from hosync.probes.threshold import split_dispersion

    t = pd.read_csv(raw / "threshold.csv")
    per_n = pd.read_csv(final_docs / "threshold_per_N.csv")
    gc = pd.read_csv(control)
    fig, axes = new_figure(3, width=7.0 / 3.0, height=2.6)
    ax = axes[0]
    ov2 = t.assign(ov2=t["ov_B_u2"] ** 2).groupby(["N", "k2", "alpha_block"])["ov2"].mean()
    n_lo, n_hi = int(t["N"].min()), int(t["N"].max())
    ks_all = sorted(per_n["k2"].unique())
    for i, k2 in enumerate(ks_all):
        ac = alpha_c_exact(k2)
        grid = np.linspace(ac - 0.1, ac + 0.1, 401)
        tree = [
            float(tree_overlap(2.0 * a * k2, k2, dispersion=split_dispersion(a, k2))) for a in grid
        ]
        ax.plot(grid, tree, "-", lw=0.9, color=SERIES[i % 6])
        hi, lo = ov2[n_hi][k2], ov2[n_lo][k2]
        ax.plot(hi.index, hi.to_numpy(), MARKERS[i % 6], ms=2.6, color=SERIES[i % 6])
        ax.plot(lo.index, lo.to_numpy(), MARKERS[i % 6], ms=2.6, mfc="white", color=SERIES[i % 6])
        ax.plot([], [], "-", marker=MARKERS[i % 6], ms=2.6, color=SERIES[i % 6], label=f"{k2}")
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"$|\langle v_B,u\rangle|^2$", fontsize=8)
    ax.set_ylim(-0.04, 0.95)
    ax.legend(
        title=r"$k_2$", title_fontsize=6.5, ncol=3, loc="upper left", columnspacing=0.6, **SMALL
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
            ms=2.6,
            capsize=1.5,
            lw=0.7,
        )
        ax.plot(
            x,
            g["alpha_0"] - g["alpha_c_split"],
            MARKERS[i % 6],
            mfc="white",
            color=SERIES[i % 6],
            ms=2.6,
        )
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel(r"$N^{-1/3}$", fontsize=8)
    ax.set_ylabel(r"measured $-$ predicted $\alpha$", fontsize=8)
    panel_label(ax, "(b)")
    ax = axes[2]
    m = gc.groupby(["k2", "offset", "ensemble"], as_index=False)["ov2"].mean()
    for i, k2 in enumerate(ks_all):
        if k2 not in (4, 9, 25):
            continue
        for ens, face, ls in (("hypergraph", SERIES[i % 6], "-"), ("graph", "white", "--")):
            g = m[(m["k2"] == k2) & (m["ensemble"] == ens)].sort_values("offset")
            ax.plot(
                g["offset"],
                g["ov2"],
                ls,
                marker=MARKERS[i % 6],
                ms=2.6,
                lw=0.7,
                color=SERIES[i % 6],
                mfc=face,
            )
        ag = (1.0 + np.sqrt(2.0 * k2 - 1.0)) / (2.0 * k2) - alpha_c_exact(k2)
        ax.axvline(ag, color=SERIES[i % 6], lw=0.6, ls=":")
    ax.axvline(0.0, color=INK2, lw=0.6)
    ax.plot([], [], "-", marker="o", ms=2.6, color=INK2, label="hypergraph")
    ax.plot([], [], "--", marker="o", ms=2.6, color=INK2, mfc="white", label="pairwise graph")
    ax.set_xlabel(r"$\alpha-\alpha_c$", fontsize=8)
    ax.set_ylabel(r"$|\langle v,u\rangle|^2$", fontsize=8)
    ax.legend(loc="upper left", **SMALL)
    panel_label(ax, "(c)")
    save_manuscript_and_preview(
        fig,
        figs / "F1_threshold",
        "Triadic layer alone. (a) Squared overlap of the Fiedler vector of B with the block vector "
        f"against alpha at N = {n_hi} (filled) and N = {n_lo} (open); lines: hypertree formula. "
        "(b) Half-overlap point minus the alpha at which that formula gives 1/4 (filled) and the "
        "zero of a linear fit to the squared overlap minus the rounded threshold (open), "
        "against N^(-1/3). (c) Squared overlap of the slow mode with the block vector for the "
        "hypergraph (filled) and for a pairwise graph with the same projected degrees (open), "
        "N = 8064, k2 = 4, 9, 25; dotted: alpha_g.",
    )
    at = m[np.isclose(m["offset"], -0.02)].pivot(index="k2", columns="ensemble", values="ov2")
    at4 = m[np.isclose(m["offset"], -0.04)].pivot(index="k2", columns="ensemble", values="ov2")
    return {
        "at_minus_002": at,
        "at_minus_004": at4,
        "reps": int(gc["rep"].nunique()),
        "N": int(gc["N"].iloc[0]),
    }
