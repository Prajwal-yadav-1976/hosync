"""Evaluate the pre-registered Phase 2 predictions (docs/phase2/PREREGISTRATION.md).

Reads docs/phase2/{scan_new,nulls_new,weighted_nulls}.csv and the baseline
docs/results/empirical_scan.csv; writes docs/phase2/results.md and the tables
docs/phase2/{predictions,nulls_summary,weighted_summary,observed_check}.csv.

    python scripts/phase2_analyze.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = Path("docs/phase2")
EXTENDED = ("aligned", "partial", "misaligned")
EPS = 1e-9
MIN_SETTINGS = 4
MIN_SAMPLES = 50
PASS_FRACTION = 0.9
BASE_MEDIAN = 0.26
KEYS = ("R_sup", "zeta_sup_mean", "zeta_sup_diag", "N_R_sup", "N_zeta_sup", "sin2_A_B")


def extended(flag: pd.Series) -> pd.Series:
    """Non-peripheral Fiedler pair."""
    return flag.isin(EXTENDED)


def label(row: pd.Series) -> str:
    """Setting label: dataset, weighting, core."""
    w = "weighted" if row["weighted"] else "unweighted"
    core = "k2>=3 core" if row["min_k2"] == 3 else "component"
    return f"{row['dataset']} {w} {core}"


def baseline() -> tuple[int, float, float]:
    """The baseline quoted in the pre-registration, recomputed."""
    b = pd.read_csv("docs/results/empirical_scan.csv")
    b = b[(b["status"] == "ok") & extended(b["flag"])]
    return len(b), float(b["sin2_A_B"].median()), float(spearmanr(b["sin2_A_B"], b["R_sup"])[0])


def p1_p2(scan: pd.DataFrame, md: list, preds: list) -> None:
    """Mechanism replicates; less alignment than contact data."""
    ok = scan[scan["status"] == "ok"]
    ext = ok[extended(ok["flag"])]
    n = len(ext)
    md += ["## P1, P2", "", f"Non-peripheral settings (mean-normalized screen): {n}", ""]
    for _, r in ext.iterrows():
        md.append(f"- {label(r)}: sin2 {r.sin2_A_B:.3f}, sup R {r.R_sup:.3f}, flag {r.flag}")
    if n < MIN_SETTINGS:
        rho, med = (float("nan"), float(ext["sin2_A_B"].median()) if n else float("nan"))
        v1 = v2 = "inconclusive"
    else:
        rho = float(spearmanr(ext["sin2_A_B"], ext["R_sup"])[0])
        med = float(ext["sin2_A_B"].median())
        v1 = "passed" if rho > 0 else "failed"
        v2 = "passed" if med > BASE_MEDIAN else "failed"
    preds.append({"prediction": "P1", "verdict": v1, "value": rho, "n": n})
    preds.append({"prediction": "P2", "verdict": v2, "value": med, "n": n})
    md += ["", f"P1: Spearman rho = {rho:.3f} over {n} settings -> {v1}"]
    md += [f"P2: median sin2 = {med:.3f} (baseline {BASE_MEDIAN}) over {n} settings -> {v2}", ""]


def null_fractions(obs: pd.Series, null: pd.DataFrame) -> dict:
    """Fractions of null samples reaching the observed values, and peripheral fraction."""
    out = {"samples": len(null)}
    out["frac_R_above"] = float(np.mean(null["R_sup"] > obs["R_sup"])) if len(null) else np.nan
    for c in ("zeta_sup_mean", "zeta_sup_diag", "N_zeta_sup"):
        out[f"frac_{c}_reach"] = float(np.mean(null[c] >= obs[c])) if len(null) else np.nan
    out["frac_peripheral"] = float(np.mean(null["flag"] == "peripheral")) if len(null) else np.nan
    out["null_R_mean"], out["null_R_sd"] = float(null["R_sup"].mean()), float(null["R_sup"].std())
    return out


def p3(scan: pd.DataFrame, nulls: pd.DataFrame, md: list, preds: list) -> pd.DataFrame:
    """Triadic rewiring raises R where the unweighted core has a shared-community pair."""
    rows = []
    md += ["## P3 and unweighted nulls", ""]
    core = scan[(scan["status"] == "ok") & (~scan["weighted"]) & (scan["min_k2"] == 3)]
    applicable = []
    for _, obs in core.iterrows():
        name = obs["dataset"]
        qualifies = bool(extended(pd.Series([obs["flag"]])).iloc[0] and obs["sin2_A_B"] < 0.5)
        for mode in ("triadic", "both"):
            null = nulls[(nulls["dataset"] == name) & (nulls["mode"] == mode)]
            rec = {"dataset": name, "mode": mode, "flag": obs["flag"], "sin2": obs["sin2_A_B"]}
            rec.update(
                {"R_obs": obs["R_sup"], "qualifies_P3": qualifies, **null_fractions(obs, null)}
            )
            rec["fallback_samples"] = int((null.get("fallbacks", pd.Series(dtype=float)) > 0).sum())
            rows.append(rec)
        if qualifies:
            r = rows[-2]
            if r["samples"] < MIN_SAMPLES:
                v = "inconclusive"
            else:
                v = "passed" if r["frac_R_above"] >= PASS_FRACTION else "failed"
            applicable.append((name, v, r["frac_R_above"], r["samples"]))
    t = pd.DataFrame(rows)
    if applicable:
        verdicts = {v for _, v, _, _ in applicable}
        overall = (
            "failed"
            if "failed" in verdicts
            else ("inconclusive" if "inconclusive" in verdicts else "passed")
        )
        for name, v, f, s in applicable:
            md.append(f"- P3 {name}: fraction above observed {f:.2f} of {s} -> {v}")
    else:
        overall = "not applicable"
        md.append(
            "- P3: no unweighted core has a non-peripheral Fiedler pair with sin2 < 0.5; "
            "the prediction does not apply to any new dataset."
        )
    preds.append({"prediction": "P3", "verdict": overall, "value": len(applicable), "n": len(core)})
    md += ["", t.round(3).to_string(), ""]
    return t


def p4(scan: pd.DataFrame, md: list, preds: list) -> None:
    """Exploratory counts, with the counting rule of Table I."""
    ok = scan[scan["status"] == "ok"]
    sd = ok["superdiffusive_mean_diag"].astype(bool)
    sdn = ok["superdiffusive_N"].astype(bool)
    per = int((sd & (ok["flag"] == "peripheral")).sum())
    ext = int((sd & extended(ok["flag"])).sum())
    ext_n = int((sdn & extended(ok["N_flag"])).sum())
    all3 = int((sd & sdn & extended(ok["flag"]) & extended(ok["N_flag"])).sum())
    md += ["## P4 (exploratory)", ""]
    md.append(f"- settings: {len(ok)}; per. {per}; ext. {ext}; ext._N {ext_n}; all three {all3}")
    for _, r in ok[sd | sdn].iterrows():
        md.append(
            f"  - {label(r)}: zeta mean {r.zeta_sup_mean:.4f}, diag {r.zeta_sup_diag:.4f}, "
            f"N {r.N_zeta_sup:.4f}, flag {r.flag}, N_flag {r.N_flag}"
        )
    preds.append({"prediction": "P4", "verdict": "exploratory", "value": all3, "n": len(ok)})
    md.append("")


def p5(w: pd.DataFrame, md: list, preds: list) -> pd.DataFrame:
    """Weighted nulls."""
    rows = []
    md += ["## P5 and weighted nulls", ""]
    for (name, k2), g in w.groupby(["dataset", "min_k2"], sort=False):
        obs = g[g["mode"] == "observed"].iloc[0]
        for variant in ("carry", "strength"):
            for mode in ("triadic", "both"):
                null = g[(g["variant"] == variant) & (g["mode"] == mode)]
                rec = {"dataset": name, "min_k2": k2, "variant": variant, "mode": mode}
                rec.update({"sin2": obs["sin2_A_B"], "R_obs": obs["R_sup"]})
                rows.append({**rec, **null_fractions(obs, null)})
    t = pd.DataFrame(rows)
    targets = (("science-gallery", 1), ("invs15", 3))
    verdicts = []
    for name, k2 in targets:
        s = t[(t.dataset == name) & (t.min_k2 == k2) & (t["mode"] == "triadic")]
        for _, r in s.iterrows():
            if r["samples"] < MIN_SAMPLES:
                v = "inconclusive"
            else:
                v = "passed" if r["frac_R_above"] >= PASS_FRACTION else "failed"
            verdicts.append(v)
            md.append(
                f"- P5 {name} min_k2={k2} {r.variant}: sin2 {r.sin2:.3f}, fraction above observed "
                f"{r.frac_R_above:.2f} of {r.samples} -> {v}"
            )
    overall = (
        "failed"
        if "failed" in verdicts
        else ("inconclusive" if "inconclusive" in verdicts else "passed")
    )
    preds.append({"prediction": "P5", "verdict": overall, "value": np.nan, "n": len(verdicts)})
    md += ["", t.round(3).to_string(), ""]
    return t


def observed_check(scan: pd.DataFrame, nulls: pd.DataFrame, md: list) -> pd.DataFrame:
    """Observed rows recomputed with the hybrid solver against scan_new (original solver)."""
    rows = []
    for _, o in nulls[nulls["mode"] == "observed"].iterrows():
        s = scan[(scan.dataset == o.dataset) & (~scan.weighted) & (scan.min_k2 == 3)].iloc[0]
        dev = {k: abs(float(o[k]) - float(s[k])) for k in KEYS}
        rows.append({"dataset": o.dataset, **dev, "max": max(dev.values())})
    t = pd.DataFrame(rows)
    md += ["## Observed rows: hybrid solver against scan_new", "", t.to_string(), ""]
    return t


def exploratory_n_screen(scan: pd.DataFrame, md: list) -> None:
    """Not pre-registered: P1 and P2 recomputed on the degree-normalized screen."""
    ok = scan[scan["status"] == "ok"]
    ext = ok[extended(ok["N_flag"])]
    b = pd.read_csv("docs/results/empirical_scan.csv")
    b = b[(b["status"] == "ok") & extended(b["N_flag"])]
    md += ["## Exploratory, not pre-registered: degree-normalized screen", ""]
    for _, r in ext.iterrows():
        md.append(f"- {label(r)}: N sin2 {r.N_sin2_A_B:.3f}, sup R_N {r.N_R_sup:.3f}, {r.N_flag}")
    rho = float(spearmanr(ext["N_sin2_A_B"], ext["N_R_sup"])[0]) if len(ext) > 2 else np.nan
    rho_b = float(spearmanr(b["N_sin2_A_B"], b["N_R_sup"])[0])
    md.append(
        f"- new datasets: {len(ext)} settings, median N sin2 {ext['N_sin2_A_B'].median():.3f}, "
        f"Spearman(N sin2, sup R_N) {rho:.3f}"
    )
    md.append(
        f"- earlier 13 datasets: {len(b)} settings, median N sin2 {b['N_sin2_A_B'].median():.3f}, "
        f"Spearman {rho_b:.3f}"
    )
    pn = ok[["pn_v2_A", "pn_v2_B"]].min(axis=1)
    dm = ok[["deg_mass_v2_A", "deg_mass_v2_B"]].min(axis=1)
    md.append(
        f"- mean screen: smaller participation number {pn.min():.2f} to {pn.max():.2f}, "
        f"smaller degree mass {dm.min():.3f} to {dm.max():.3f}"
    )
    md.append("")


def main() -> None:
    """Write tables and results.md."""
    scan = pd.read_csv(D / "scan_new.csv")
    nulls = pd.read_csv(D / "nulls_new.csv")
    w = pd.read_csv(D / "weighted_nulls.csv")
    n0, med0, rho0 = baseline()
    md = [
        "# Phase 2 results",
        "",
        f"Baseline recomputed: {n0} settings, median sin2 {med0:.3f}, Spearman {rho0:.3f}",
        "",
    ]
    preds: list = []
    p1_p2(scan, md, preds)
    t3 = p3(scan, nulls, md, preds)
    p4(scan, md, preds)
    t5 = p5(w, md, preds)
    exploratory_n_screen(scan, md)
    oc = observed_check(scan, nulls, md)
    pr = pd.DataFrame(preds)
    md = md[:4] + ["## Verdicts", "", pr.to_string(index=False), ""] + md[4:]
    pr.to_csv(D / "predictions.csv", index=False, float_format="%.6g")
    t3.to_csv(D / "nulls_summary.csv", index=False, float_format="%.6g")
    t5.to_csv(D / "weighted_summary.csv", index=False, float_format="%.6g")
    oc.to_csv(D / "observed_check.csv", index=False, float_format="%.6g")
    (D / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
