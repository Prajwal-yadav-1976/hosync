"""Control: is the triadic transition that of a weighted pairwise graph with the same degrees?

The projected triadic adjacency A2 has 2 m_i in-block and 2 (k2 - m_i) global
neighbours per node. A pairwise graph with exactly these numbers, drawn by stub
matching (in-block stubs within the block, the rest globally), has the two-type
signed growth eta_g = 2 alpha k2 - 1 against the branching rho_g = 2 k2 - 1, so
its block mode separates at

    alpha_g = [1 + sqrt(2 k2 - 1)] / (2 k2),

against alpha_c = [1 + sqrt((k2 - 1) / 2)] / k2 for the hypergraph. This script
draws both ensembles at the same (N, k2, alpha), with the same floor/ceil
in-block counts, and records the squared overlap of the Fiedler vector with the
block vector. Output: docs/results/graph_control.csv.

    python scripts/graph_control.py --jobs 2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from hosync.probes.threshold import alpha_c_exact, hyperedge_adjacency  # noqa: E402
from hosync.structures import higher_order_sbm, two_block_partition  # noqa: E402
from hosync.structures.sbm import _match, _repair_pairs, split_in_block  # noqa: E402

SEED = 20261127
K2_VALUES = (4, 6, 9, 12, 16, 25)


def alpha_g(k2: float) -> float:
    """Threshold of the stub-matched pairwise graph with the projected degrees."""
    return float((1.0 + np.sqrt(2.0 * k2 - 1.0)) / (2.0 * k2))


def graph_adjacency(n: int, k2: int, alpha: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Pairwise graph: 2 m_i in-block and 2 (k2 - m_i) global stubs, matched at random."""
    blocks = two_block_partition(n)
    m = split_in_block(np.full(n, k2), alpha, blocks, 1, rng)
    pools = []
    for b in (0, 1):
        idx = np.flatnonzero(blocks == b)
        pools.append(idx[_match(2 * m[idx], 2, rng)])
    pools.append(_match(2 * (k2 - m), 2, rng))
    _repair_pairs(pools, rng, 200 * sum(len(p) for p in pools) + 10_000)
    e = np.concatenate(pools)
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return (adj + adj.T).tocsr()


def top_overlap(adj: sp.csr_matrix, u: np.ndarray) -> tuple[float, float]:
    """Second-largest eigenvalue of a regular adjacency and |<v2, u>|^2."""
    v0 = np.random.default_rng(1).standard_normal(adj.shape[0])
    lam, vec = spla.eigsh(adj.astype(float), k=3, which="LA", v0=v0, tol=1e-10)
    order = np.argsort(lam)[::-1]
    return float(lam[order][1]), float((vec[:, order][:, 1] @ u) ** 2)


def run(n: int, k2: int, offset: float, rep: int) -> list[dict]:
    """Both ensembles at alpha = alpha_c + offset."""
    alpha = float(alpha_c_exact(k2) + offset)
    blocks = two_block_partition(n)
    u = np.where(blocks == 0, 1.0, -1.0) / np.sqrt(n)
    ss = np.random.SeedSequence([SEED, n, k2, int(round(1000 * offset)) + 500, rep])
    s_h, s_g = ss.spawn(2)
    h = higher_order_sbm(blocks, 10, 9, k2, alpha, seed=s_h)
    lam_h, ov_h = top_overlap(hyperedge_adjacency(h.triangles, n), u)
    lam_g, ov_g = top_overlap(graph_adjacency(n, k2, alpha, np.random.default_rng(s_g)), u)
    base = {"N": n, "k2": k2, "offset": offset, "alpha": alpha, "rep": rep}
    base |= {"alpha_c": alpha_c_exact(k2), "alpha_g": alpha_g(k2)}
    return [
        base | {"ensemble": "hypergraph", "lam2_adj": lam_h, "ov2": ov_h},
        base | {"ensemble": "graph", "lam2_adj": lam_g, "ov2": ov_g},
    ]


def main() -> None:
    """Run the grid and write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=8064)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="docs/results/graph_control.csv")
    args = ap.parse_args()
    offsets = np.round(np.arange(-0.12, 0.0401, 0.02), 3)
    tasks = [
        (args.N, k2, float(o), r) for k2 in K2_VALUES for o in offsets for r in range(args.reps)
    ]
    rows = Parallel(n_jobs=args.jobs)(delayed(run)(*t) for t in tasks)
    df = pd.DataFrame([r for pair in rows for r in pair])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6g")
    print(df.groupby(["k2", "offset", "ensemble"])["ov2"].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
