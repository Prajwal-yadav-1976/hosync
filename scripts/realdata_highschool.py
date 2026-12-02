"""Real-data check on contact-high-school: R(s), zeta(s) and class-span fractions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from hosync.empirical import (
    build_two_layer,
    load_benson_labeled,
    load_xgi_json,
    two_layer_observables,
)
from hosync.observables import S_GRID, VARIANTS
from hosync.plotting import INK, INK2, MARKERS, SERIES, new_figure, save_with_caption

BENSON_DIR = Path("data/contact-high-school")
XGI_JSON = Path("data/xgi_contact_high_school/contact-high-school.json")
VARIANT_TEXT = {
    "sumB_mean": "sumB / mean (A = L1/K1, B = L2/K2)",
    "sumB_diag": "sumB / diag (A = L1/K1, B = L2/(2 K2))",
    "driveA_mean": "driveA / mean",
    "driveA_diag": "driveA / diag",
}


def load() -> tuple[Counter, np.ndarray | None, str]:
    """Labelled Benson files if present, else the XGI copy without labels."""
    if (BENSON_DIR / "node-labels-contact-high-school.txt").exists():
        counts, labels = load_benson_labeled(BENSON_DIR, "contact-high-school")
        return counts, labels, "benson-labeled"
    if XGI_JSON.exists():
        return load_xgi_json(XGI_JSON), None, "xgi-zenodo-21909303"
    raise FileNotFoundError("no contact-high-school data under data/")


def curves_figure(rows: list[dict], source: str, path: Path) -> None:
    """R(s) and zeta(s) for the four conventions, unweighted and weighted."""
    fig, axes = new_figure(2, width=4.6)
    for ax, obs, label in ((axes[0], "R", "R(s)"), (axes[1], "zeta", "zeta(s)")):
        for row in rows:
            ls = "-" if row["weighting"] == "unweighted" else "--"
            i = 0 if row["min_k2"] == 1 else 1
            ax.plot(
                S_GRID,
                [row[f"{obs}_s{s:.2f}"] for s in S_GRID],
                color=SERIES[i],
                linestyle=ls,
                marker=MARKERS[i],
                markersize=4,
                label=f"{row['weighting']}, k2 >= {row['min_k2']} ({row['n_nodes']} nodes)",
            )
        if obs == "zeta":
            ax.axhline(0, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_xlabel("s", color=INK2, fontsize=9)
        ax.set_ylabel(label, color=INK2, fontsize=9)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labs,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
    save_with_caption(
        fig,
        path,
        f"contact-high-school ({source}): R(s) and zeta(s) for L(s) = (1 - s) A + s B, "
        "L1 from size-2 and L2 from size-3 hyperedges on the nodes in both layers' common "
        "connected component (blue) and on its k2 >= 3 core (orange). Convention: budget "
        "sumB (sigma + sigma_delta = const), normalization mean (A = L1/K1_bar, "
        "B = L2/K2_bar, mean weighted degrees); "
        "node normalization is not defined here because degrees are heterogeneous. Solid: "
        "unweighted unique hyperedges (as in Nakajima et al.); dashed: weighted by number of "
        "timestamped occurrences.",
    )


def main() -> None:
    """Load data, compute observables for both weightings, write CSV and figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs/pilot_axis2")
    ap.add_argument("--figs", default="figures/pilot_axis2")
    args = ap.parse_args()
    docs, figs = Path(args.docs), Path(args.figs)
    docs.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    counts, labels, source = load()
    sizes = Counter(len(e) for e in counts)
    nodes = {v for e in counts for v in e}
    print(
        f"source {source}: {len(nodes)} nodes, {len(counts)} unique hyperedges, "
        f"{sum(counts.values())} with multiplicity, sizes {sorted(sizes.items())}"
    )
    rows = []
    for min_k2 in (1, 3):
        for weighted in (False, True):
            tl = build_two_layer(counts, labels, weighted=weighted, min_k2=min_k2)
            obs = two_layer_observables(tl)
            row = {
                "source": source,
                "weighting": "weighted" if weighted else "unweighted",
                "min_k2": min_k2,
            }
            row["raw_nodes"] = len(nodes)
            row["raw_unique_hyperedges"] = len(counts)
            row.update({f"raw_size{k}": v for k, v in sorted(sizes.items())})
            row.update(obs)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(docs / "realdata_highschool.csv", index=False, float_format="%.6g")
    curves_figure(rows, source, figs / "realdata_highschool_R_zeta.png")
    keys = ["weighting", "min_k2", "n_nodes", "n_edges", "n_triangles"]
    keys += ["k1_mean", "k2_mean", "k2_min"]
    keys += ["lam2_A", "lam3_A", "lam2_B", "lam3_B", "sin2_A_B", "ipr_v2_A", "ipr_v2_B"]
    for var in VARIANTS:
        keys += [f"R_max_{var}", f"R_argmax_s_{var}", f"zeta_max_{var}"]
    keys += [k for k in df.columns if k.startswith("class_span") or k == "n_classes"]
    print(df[keys].T.to_string())


if __name__ == "__main__":
    main()
