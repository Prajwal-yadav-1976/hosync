"""Cell Ritz bound on real two-layer cores: does the cell picture predict R and zeta?

The synthetic Axis 2 mechanism: R is set by the cells into which the two
orders' Fiedler vectors cut the nodes (four cells there, R^2 = 0.9998). On a
real core the sign pattern of (v2(A), v2(B)) defines the cells (three on the
science-gallery k2 >= 3 core). For each trial subspace, lambda2 of the mixture
is replaced by its lowest Ritz value there, giving upper bounds on R and
zeta (hosync.observables.ritz_curves) to compare with the exact values. 'span'
is the fraction of the exact mixture Fiedler vector (at the s maximizing R,
sumB/mean) inside each subspace:

sign_cells       centered indicators of the nonempty sign cells
fiedler_pair     span of v2(A) and v2(B)
weighted_cells   v2(A) and v2(B) restricted to each sign cell
weighted_cells_v23  v2 and v3 of both layers restricted to each sign cell
louvain_pairwise centered indicators of the pairwise Louvain communities
louvain_joint    centered indicators of the pairwise x triadic Louvain overlap

    python scripts/realdata_cell_bound.py
    python scripts/realdata_cell_bound.py --datasets science-gallery --min-k2 3 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from networkx.algorithms.community import louvain_communities

sys.path.insert(0, str(Path(__file__).resolve().parent))

import realdata_inspect as ri  # noqa: E402
from hosync.empirical import (  # noqa: E402
    TwoLayer,
    build_two_layer,
    counts_from_xgi,
    load_xgi_cached,
)
from hosync.observables import (  # noqa: E402
    S_GRID,
    VARIANTS,
    lowest_eigs,
    mixture_curves,
    ritz_curves,
)
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian  # noqa: E402

DEFAULT = ("science-gallery", "contact-high-school")


def labels_from(communities, n: int) -> np.ndarray:
    """Community index per node."""
    lab = np.empty(n, dtype=int)
    for k, c in enumerate(communities):
        lab[list(c)] = k
    return lab


def indicators(labels: np.ndarray) -> np.ndarray:
    """Indicator columns of each label value."""
    return (labels[:, None] == np.unique(labels)[None, :]).astype(float)


def bases(tl: TwoLayer, xa: np.ndarray, xb: np.ndarray, seed: int = 1) -> dict:
    """Every trial subspace as an N x r matrix (centered and orthonormalized later).

    xa, xb hold the lowest three eigenvectors of A and B (columns 0, 1, 2).
    """
    va, vb = xa[:, 1], xb[:, 1]
    cell = 2 * (va >= 0).astype(int) + (vb >= 0).astype(int)
    g1, g2 = ri.layer_graphs(tl)
    lab1 = labels_from(louvain_communities(g1, weight="weight", seed=seed), tl.n_nodes)
    lab2 = labels_from(louvain_communities(g2, weight="weight", seed=seed), tl.n_nodes)
    weighted, weighted23 = [], []
    for c in np.unique(cell):
        m = (cell == c).astype(float)
        weighted += [va * m, vb * m]
        weighted23 += [xa[:, 1] * m, xa[:, 2] * m, xb[:, 1] * m, xb[:, 2] * m]
    return {
        "sign_cells": indicators(cell),
        "fiedler_pair": np.column_stack([va, vb]),
        "weighted_cells": np.column_stack(weighted),
        "weighted_cells_v23": np.column_stack(weighted23),
        "louvain_pairwise": indicators(lab1),
        "louvain_joint": indicators(lab1 * (lab2.max() + 1) + lab2),
    }


def summarize(curves: dict, s_grid=S_GRID) -> dict:
    """max_s R, argmax and max_s zeta per variant."""
    s_arr = np.asarray(s_grid, dtype=float)
    out = {}
    for var in VARIANTS:
        r, z = curves[var]
        out[var] = {
            "R_max": float(r.max()),
            "R_argmax_s": float(s_arr[int(r.argmax())]),
            "zeta_max": float(z.max()),
        }
    return out


def analyse(tl: TwoLayer) -> dict:
    """Exact curves and every Ritz bound for one core."""
    n = tl.n_nodes
    l1 = pairwise_laplacian(tl.edges, n, tl.edge_weights)
    l2 = triadic_laplacian(tl.triangles, n, tl.triangle_weights)
    k1, k2 = np.asarray(l1.diagonal()), np.asarray(l2.diagonal()) / 2.0
    a, b = l1 / k1.mean(), l2 / k2.mean()
    _, xa = lowest_eigs(a, 3, vectors=True)
    _, xb = lowest_eigs(b, 3, vectors=True)
    exact = mixture_curves(a, b, k1.mean(), k2.mean())
    report = {"n_nodes": n, "exact": summarize(exact), "bounds": {}}
    lam_exact = exact["lam2_mix"]
    s_star = report["exact"]["sumB_mean"]["R_argmax_s"]
    _, xm = lowest_eigs((1.0 - s_star) * a + s_star * b, 2, vectors=True)
    w_star = xm[:, 1]
    report["s_star_sumB_mean"] = s_star
    for name, basis in bases(tl, xa, xb).items():
        cur = ritz_curves(a, b, basis, k1.mean(), k2.mean())
        rank = int(np.linalg.matrix_rank(basis - basis.mean(axis=0, keepdims=True)))
        rel = (cur["ritz_mix"] - lam_exact) / lam_exact
        centered = basis - basis.mean(axis=0, keepdims=True)
        u, sv, _ = np.linalg.svd(centered, full_matrices=False)
        q = u[:, sv > 1e-10 * max(1.0, float(sv.max()))]
        report["bounds"][name] = {
            "rank": rank,
            "span_fraction_exact_mode": float(np.sum((q.T @ w_star) ** 2)),
            "lambda2_mix_rel_excess_max": float(rel.max()),
            "lambda2_mix_rel_excess_s05": float(
                rel[int(np.argmin(np.abs(np.asarray(S_GRID) - 0.5)))]
            ),
            **summarize(cur),
        }
    return report


def main() -> None:
    """Run every dataset and core; write JSON and print a compact table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT))
    ap.add_argument("--min-k2", nargs="+", type=int, default=[3])
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--out", default="docs/realdata_inspect")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        counts, _ = counts_from_xgi(load_xgi_cached(name))
        for min_k2 in args.min_k2:
            tl = build_two_layer(counts, None, weighted=args.weighted, min_k2=min_k2)
            rep = analyse(tl)
            tag = f"{name}_k2ge{min_k2}{'_weighted' if args.weighted else ''}_cell_bound"
            (out / f"{tag}.json").write_text(json.dumps(rep, indent=2) + "\n")
            print(f"\n{name}, k2 >= {min_k2}, N = {rep['n_nodes']}")
            head = f"{'subspace':<19}{'rank':>5}{'span':>7}{'dlam2/lam2':>11}"
            head += "".join(f"{'R ' + v:>17}{'zeta ' + v:>19}" for v in VARIANTS)
            print(head)
            ex = rep["exact"]
            row = f"{'exact':<19}{'':>5}{1.0:>7.3f}{0.0:>11.3f}"
            row += "".join(f"{ex[v]['R_max']:>17.3f}{ex[v]['zeta_max']:>19.3f}" for v in VARIANTS)
            print(row)
            for bname, bd in rep["bounds"].items():
                row = f"{bname:<19}{bd['rank']:>5}{bd['span_fraction_exact_mode']:>7.3f}"
                row += f"{bd['lambda2_mix_rel_excess_max']:>11.3f}"
                row += "".join(
                    f"{bd[v]['R_max']:>17.3f}{bd[v]['zeta_max']:>19.3f}" for v in VARIANTS
                )
                print(row)
            print(f"wrote {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
