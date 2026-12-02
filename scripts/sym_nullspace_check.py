"""Ground-state mismatch of the degree-normalized L_sym(s) on Axis 3 instances.

Regenerates a subset of the Axis 3 instances from their seeds (identical to
scripts/axis3_heterogeneity.py) and records, per instance, the cosine c
between the layer ground states D1^1/2 1 and D2^1/2 1, max_s lambda1(L_sym(s)),
its bound 1 - c^2, max_s lambda1 / lambda2 over 0 < s < 1, and min_s R. Writes
docs/sym_nullspace/axis3_subset.csv and prints a summary per condition.

    python scripts/sym_nullspace_check.py
    python scripts/sym_nullspace_check.py --n 2004 --reps 4 --jobs 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import axis3_heterogeneity as a3  # noqa: E402
from hosync.observables import sym_observables  # noqa: E402
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian  # noqa: E402

ALPHA_IDX = (0, 6, 10, 20)


def one(part: str, n: int, k2: int, ci: int, xi: int, rep: int) -> dict:
    """Ground-state diagnostics of one regenerated instance."""
    h, attempt = a3.generate(a3.FULL, part, n, k2, ci, xi, rep)
    if h is None:
        return {"part": part, "N": n, "k2_target": k2, "cond": ci, "x_index": xi, "rep": rep}
    sym = sym_observables(pairwise_laplacian(h.edges, n), triadic_laplacian(h.triangles, n))
    sym.pop("_rw_v2_A")
    sym.pop("_rw_v2_B")
    spec, coupling = a3.CONDITIONS[ci]
    return {
        "part": part,
        "N": n,
        "k2_target": k2,
        "cond": ci,
        "x_index": xi,
        "rep": rep,
        "cond_label": f"{spec} {coupling}",
        "alpha_block": h.alpha_block,
        "p_swap": a3.FULL["B_p"][xi] if part == "B" else 0.0,
        **sym,
    }


def main() -> None:
    """Run the subset and summarize."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=996)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="docs/sym_nullspace")
    args = ap.parse_args()
    tasks = []
    for ci in range(len(a3.CONDITIONS)):
        for rep in range(args.reps):
            for k2 in a3.FULL["A_k2"]:
                tasks += [("A", args.n, k2, ci, xi, rep) for xi in ALPHA_IDX]
            tasks += [("B", args.n, 12, ci, xi, rep) for xi in range(len(a3.FULL["B_p"]))]
    rows = Parallel(n_jobs=args.jobs)(delayed(one)(*t) for t in tasks)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"axis3_subset_N{args.n}.csv", index=False, float_format="%.6g")
    df["R_neg"] = df["R_min_sumB_sym"] < -1e-10
    g = df.groupby(["part", "k2_target", "cond_label"])
    cols = {
        "ground_cos_sym": "mean",
        "lam1_max_sumB_sym": "max",
        "lam1_bound_max_sumB_sym": "max",
        "lam1_over_lam2_max_sumB_sym": "max",
        "R_min_sumB_sym": "min",
        "R_neg": "mean",
    }
    summary = g.agg(cols).reset_index()
    summary.to_csv(out / f"summary_N{args.n}.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\n{len(df)} instances; wrote {out}")


if __name__ == "__main__":
    main()
