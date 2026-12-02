"""Table I: every empirical hypergraph of the screen.

Reads docs/results/empirical_scan.csv (exact suprema, written by
empirical_screen.py) when present, otherwise the earlier scan
docs/realdata_scan/crossorder_scan.csv (grid maxima), and writes
paper/table_empirical.tex. The main row of each dataset is the unweighted core
with k2 >= 3, or the common component when no such core exists; the last two
columns count, over the four settings (unweighted or weighted, k2 >= 1 or >= 3),
those in which zeta > 0 under both normalizations, split by the screen.

    python scripts/table_empirical.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ORDER = (
    ("contact-primary-school", "Primary school"),
    ("contact-high-school", "High school"),
    ("hospital-lyon", "Hospital ward"),
    ("invs13", "Workplace 2013"),
    ("invs15", "Workplace 2015"),
    ("sfhh-conference", "Conference (SFHH)"),
    ("hypertext-conference", "Conference (HT09)"),
    ("science-gallery", "Science gallery"),
    ("malawi-village", "Village"),
    ("email-enron", "Email (Enron)"),
    ("email-eu", "Email (EU)"),
    ("house-committees", "House committees"),
    ("senate-committees", "Senate committees"),
)
NEW_ORDER = (
    ("senate-bills", "Senate bills"),
    ("house-bills", "House bills"),
    ("tags-math-sx", "Math tags"),
    ("cs-cocitations", "CS co-citations$^{b}$"),
)


def load() -> tuple[pd.DataFrame, bool]:
    """Scan rows with uniform column names, and whether they are exact suprema."""
    new = Path("docs/results/empirical_scan.csv")
    if new.exists():
        d = pd.read_csv(new)
        extra = Path("docs/phase2/scan_new.csv")
        if extra.exists():
            d = pd.concat([d, pd.read_csv(extra)], ignore_index=True)
        d["R"] = d["R_sup"]
        d["z_mean"], d["z_diag"] = d["zeta_sup_mean"], d["zeta_sup_diag"]
        d["weighting"] = np.where(d["weighted"], "weighted", "unweighted")
        return d, True
    d = pd.read_csv("docs/realdata_scan/crossorder_scan.csv")
    d["R"] = d["R_max_sumB_mean"]
    d["z_mean"] = d[["zeta_max_sumB_mean", "zeta_max_driveA_mean"]].max(axis=1)
    d["z_diag"] = d[["zeta_max_sumB_diag", "zeta_max_driveA_diag"]].max(axis=1)
    return d, False


def fmt(x: float, nd: int = 3) -> str:
    """Number or a dash."""
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"


def main() -> None:
    """Write the LaTeX table."""
    import sys

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/table_empirical.tex")
    d, exact = load()
    if not exact:
        raise SystemExit("needs docs/results/empirical_scan.csv from empirical_screen.py")
    ok = d[d["status"] == "ok"].copy()
    ok["sd"] = (ok["z_mean"] > 1e-9) & (ok["z_diag"] > 1e-9)
    ok["sdN"] = ok["N_zeta_sup"] > 1e-9
    lines = []
    order = list(ORDER)
    if (ok["dataset"] == NEW_ORDER[0][0]).any():
        order += [("", r"\hline")] + list(NEW_ORDER)
    for key, label in order:
        if not key:
            lines.append(r"\hline")
            continue
        rows = ok[ok["dataset"] == key]
        if rows.empty:
            lines.append(
                rf"{label} & \multicolumn{{12}}{{l}}{{no node in both a size-2 and a size-3 "
                r"hyperedge}\\"
            )
            continue
        main_rows = rows[(rows["weighting"] == "unweighted") & (rows["min_k2"] == 3)]
        note = ""
        if main_rows.empty:
            main_rows = rows[(rows["weighting"] == "unweighted") & (rows["min_k2"] == 1)]
            note = r"$^{a}$"
        r = main_rows.iloc[0]
        sd = rows[rows["sd"]]
        n_per = int((sd["flag"] == "peripheral").sum())
        n_ext = int((sd["flag"] != "peripheral").sum())
        n_ext_n = int((rows["sdN"] & (rows["N_flag"] != "peripheral")).sum())
        lines.append(
            rf"{label}{note} & {int(r['n_nodes'])} & {r['k1_mean']:.1f} & {r['k2_mean']:.1f} & "
            rf"{fmt(r['sin2_A_B'], 2)} & {r['flag']} & {fmt(r['R'])} & {fmt(r['z_mean'])} & "
            rf"{fmt(r['z_diag'])} & {fmt(r['N_zeta_sup'])} & {n_per} & {n_ext} & {n_ext_n}\\"
        )
    tex = [
        r"\begin{table*}",
        r"\caption{The empirical hypergraphs; the last four, below the line, were added under "
        r"the pre-registration of Sec.~\ref{sec:empirical}. Main row: unweighted core in which "
        r"every node lies in at least three triangles. $N$, mean pairwise and triadic degrees, "
        r"$\sin^2\theta$ between the Fiedler vectors of $A$ and $B$, and the screen of "
        r"Sec.~\ref{sec:hetero} on the mean-normalized layers (peripheral: participation number "
        r"below 10 or degree mass below 0.5; otherwise aligned, partial or misaligned by "
        r"$\sin^2\theta$). Suprema over $s$ of $R$ and of $\zeta$ under the mean and diag "
        r"normalizations and under $N(s)$, Eq.~\eqref{eq:rw}. Last three columns: of the four "
        r"settings (unweighted or weighted, common component or core), the number in which "
        r"$\sup_s\zeta>0$ under both normalizations on a peripheral (per.) or a non-peripheral "
        r"(ext.) Fiedler pair, and the number in which $\sup_s\zeta_N>0$ on a non-peripheral pair "
        r"of the degree-normalized layers (ext.$_N$). $^{a}$No core with $k_2\ge3$; common "
        r"connected component. $^{b}$Every hyperedge occurs once, so the weighted settings "
        r"coincide with the unweighted ones.}",
        r"\label{tab:empirical}",
        r"\begin{ruledtabular}",
        r"\begin{tabular}{lrrrrlrrrrrrr}",
        r"Dataset & $N$ & $\avg{k_1}$ & $\avg{k_2}$ & $\sin^2\theta$ & screen & $\sup_sR$ & "
        r"$\sup_s\zeta$ mean & $\sup_s\zeta$ diag & $\sup_s\zeta_N$ & per. & ext. & "
        r"ext.$_N$\\",
        r"\hline",
        *lines,
        r"\end{tabular}",
        r"\end{ruledtabular}",
        r"\end{table*}",
    ]
    out.write_text("\n".join(tex) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
