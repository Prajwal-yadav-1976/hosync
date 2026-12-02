"""Phase 1 of the final push: four theory checks, resumable, one CSV per part.

surrogate : hypergraph against a pairwise graph with the same projected degrees,
            same pairwise layer, k2 in {6, ..., 10}, alpha = x alpha_c (x = 0, 0.5),
            N in {8064, 16128}, 8 realizations; exact suprema and endpoint slopes
eigen     : eigenratio lambda_N / lambda_2 of L(t) on the shared (coarse, N = 4032)
            and misaligned (N = 2016) instances of the paper, same seeds; on the
            shared ones also the exact initial slope R'(0+) and its ingredients
uniform4  : 4-uniform layer alone, k in {4, 7, 10, 13}, alpha = alpha_c(4) + offset,
            N from 1008 to 16128; squared overlap of the Fiedler vector with the block
            vector and the top eigenvalues of the projected adjacency
q3        : triangles, three equal blocks, k2 = 9, N in {4032, 16128}; squared
            projection of the two leading non-trivial eigenvectors on the block space

    python scripts/phase1_runs.py --parts surrogate eigen --jobs 2
    python scripts/phase1_runs.py --parts uniform4 q3 --jobs 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import final_runs as fr  # noqa: E402
import graph_control as gc  # noqa: E402
from hosync.observables import block_indicator, normalized_layers  # noqa: E402
from hosync.observables.exact import exact_sup_observables, lam2_deflated  # noqa: E402
from hosync.probes.threshold import alpha_c_exact, hyperedge_adjacency  # noqa: E402
from hosync.runner import append_rows, load_keys  # noqa: E402
from hosync.structures import (  # noqa: E402
    ALPHA_GRID,
    higher_order_sbm,
    swap_partition,
    two_block_partition,
)
from hosync.structures.uniform import uniform_layer  # noqa: E402

TAG = 60
SURR_K2 = (6, 7, 8, 9, 10)
SURR_X = (0.0, 0.5)
U4_K = (4, 7, 10, 13)
U4_OFFSETS = tuple(
    np.round(np.r_[[-0.10, -0.08, -0.06], np.arange(-0.04, 0.0601, 0.005), [0.08, 0.10]], 4)
)
U4_REPS = {1008: 16, 2016: 8, 4032: 8, 8064: 4, 16128: 4}
Q3_OFFSETS = tuple(np.round(np.arange(-0.06, 0.0601, 0.01), 3))
KEYS = {
    "surrogate": ("N", "k2", "x_index", "rep"),
    "eigen": ("set", "k2", "alpha_key", "x_index", "rep"),
    "uniform4": ("N", "k", "x_index", "rep"),
    "q3": ("N", "x_index", "rep"),
}
TYPES = {
    "surrogate": (int, int, int, int),
    "eigen": (str, int, float, int, int),
    "uniform4": (int, int, int, int),
    "q3": (int, int, int),
}


def bulk_edge_hyper(k2: float) -> float:
    """lambda_e of B = L2 / k2 for the triangle layer."""
    return 2.0 - (1.0 + 2.0 * np.sqrt(2.0 * (k2 - 1.0))) / k2


def bulk_edge_graph(k2: float) -> float:
    """lambda_e of (2 k2 I - A_g) / k2 for a random 2 k2-regular graph."""
    return 2.0 - 2.0 * np.sqrt(2.0 * k2 - 1.0) / k2


def tasks_for(part: str) -> list[tuple]:
    """Task keys, realization by realization."""
    out: list[tuple] = []
    if part == "surrogate":
        for rep in range(8):
            out += [(n, k2, xi, rep) for n in (8064, 16128) for k2 in SURR_K2 for xi in range(2)]
    elif part == "eigen":
        for rep in range(8):
            out += [("shared", k2, -1.0, xi, rep) for k2 in fr.K2_VALUES for xi in range(21)]
            out += [
                ("misaligned", k2, a, xi, rep)
                for a in (0.7, 0.8, 0.9, 0.98)
                for k2 in (6, 12, 25)
                for xi in range(len(fr.P_GRID))
            ]
    elif part == "uniform4":
        rmax = max(U4_REPS.values())
        for rep in range(rmax):
            out += [
                (n, k, xi, rep)
                for n, reps in U4_REPS.items()
                if rep < reps
                for k in U4_K
                for xi in range(len(U4_OFFSETS))
            ]
    elif part == "q3":
        for rep in range(4):
            out += [(n, xi, rep) for n in (4032, 16128) for xi in range(len(Q3_OFFSETS))]
    return out


def run_surrogate(n: int, k2: int, xi: int, rep: int) -> list[dict]:
    """Same pairwise layer, triadic layer as hypergraph or as a projected-degree graph."""
    alpha = float(SURR_X[xi] * alpha_c_exact(k2))
    ss = np.random.SeedSequence([fr.BASE_SEED, TAG, n, k2, xi, rep])
    s_h, s_g = ss.spawn(2)
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), fr.K1, fr.K1_IN, k2, alpha, seed=s_h)
    a, b = normalized_layers(h, "mean")
    adj = gc.graph_adjacency(n, k2, alpha, np.random.default_rng(s_g))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    b_g = (sp.diags(deg) - adj).tocsr() / k2
    rows = []
    for ens, bb, edge in (
        ("hypergraph", b, bulk_edge_hyper(k2)),
        ("graph", b_g, bulk_edge_graph(k2)),
    ):
        obs = exact_sup_observables(a, bb)
        row = {"N": n, "k2": k2, "x_index": xi, "rep": rep, "alpha_block": alpha}
        row.update({"ensemble": ens, "deg_min": float(deg.min()), "deg_max": float(deg.max())})
        row.update({"lam_e_pred": edge, "slope_mean_pred": 1.0 / edge - 1.0})
        row["slope_diag_pred"] = 2.0 / edge - 1.0
        row.update({k: v for k, v in obs.items() if not k.startswith("_")})
        row["seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
    return rows


def lam_max(m: sp.spmatrix, v0: np.ndarray | None) -> tuple[float, np.ndarray]:
    """Largest eigenpair of a symmetric matrix by Lanczos."""
    if v0 is None:
        v0 = np.random.default_rng(2).standard_normal(m.shape[0])
    w, v = spla.eigsh(m, k=1, which="LA", v0=v0, tol=1e-12, maxiter=50 * m.shape[0])
    return float(w[0]), v[:, 0]


def eigenratio(a: sp.spmatrix, b: sp.spmatrix) -> dict:
    """lambda_N / lambda_2 of the layers and its minimum over the mixture L(t).

    lambda_N(L(t)) is convex and lambda_2(L(t)) concave in t, so their ratio is
    quasi-convex and a bounded search finds its minimum. The ratio is invariant
    under the overall factor of every convention, so the result does not depend on
    the normalization or the budget.
    """
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    state: dict = {"v2": None, "vn": None}
    cache: dict = {}

    def ends(t: float) -> tuple[float, float]:
        key = round(float(t), 12)
        if key not in cache:
            m = (1.0 - t) * a + t * b
            w2, v2 = lam2_deflated(m, v0=state["v2"])
            state["v2"] = v2[:, 0]
            wn, vn = lam_max(m, state["vn"])
            state["vn"] = vn
            cache[key] = (float(w2[0]), wn)
        return cache[key]

    l2a, lna = ends(0.0)
    state["v2"], state["vn"] = None, None
    l2b, lnb = ends(1.0)
    qa, qb = lna / l2a, lnb / l2b
    res = minimize_scalar(
        lambda t: ends(t)[1] / ends(t)[0],
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    t_star = float(res.x)
    q_star = float(res.fun)
    if min(qa, qb) < q_star:
        q_star, t_star = (qa, 0.0) if qa <= qb else (qb, 1.0)
    l2s, lns = ends(t_star)
    return {
        "lamN_A": lna,
        "lamN_B": lnb,
        "Q_A": qa,
        "Q_B": qb,
        "Q_min": q_star,
        "Q_t": t_star,
        "lam2_at_Qt": l2s,
        "lamN_at_Qt": lns,
        "Q_gain": min(qa, qb) / q_star - 1.0,
    }


def run_eigen(which: str, k2: int, alpha: float, xi: int, rep: int) -> dict:
    """Eigenratio (and on the shared set the exact initial slope) on a paper instance."""
    t0 = time.perf_counter()
    key_alpha = alpha
    if which == "shared":
        n = 4032
        alpha = ALPHA_GRID[xi]
        ss = np.random.SeedSequence([fr.BASE_SEED, fr.TAGS["axis1"], n, k2, xi, rep])
        h = higher_order_sbm(two_block_partition(n), fr.K1, fr.K1_IN, k2, alpha, seed=ss)
        p = 0.0
    else:
        n = 2016
        p = fr.P_GRID[xi]
        ss = np.random.SeedSequence(
            [fr.BASE_SEED, fr.TAGS["axis2"], n, k2, int(round(100 * alpha)), xi, rep]
        )
        s_swap, s_gen = ss.spawn(2)
        b1 = two_block_partition(n)
        b2, _ = swap_partition(b1, p, np.random.default_rng(s_swap))
        h = higher_order_sbm(b1, fr.K1, fr.K1_IN, k2, alpha, blocks2=b2, seed=s_gen)
    a, b = normalized_layers(h, "mean")
    row = {"set": which, "k2": k2, "alpha_key": key_alpha, "x_index": xi, "rep": rep}
    row.update({"alpha_block": alpha, "p": p})
    row.update(eigenratio(a, b))
    for col in ("lam2_A", "lam3_A", "lam2_B", "vA_B_vA", "qA2", "uBu", "R_slope0", "R_slope0_fd"):
        row[col] = float("nan")
    if which == "shared":
        wa, va = lam2_deflated(sp.csr_matrix(a), k=2)
        wb, _ = lam2_deflated(sp.csr_matrix(b), k=2)
        v = va[:, 0]
        u = block_indicator(h.blocks1)
        vbv = float(v @ (b @ v))
        row.update({"lam2_A": float(wa[0]), "lam3_A": float(wa[1]), "lam2_B": float(wb[0])})
        row.update({"vA_B_vA": vbv, "qA2": float((v @ u) ** 2), "uBu": float(u @ (b @ u))})
        row["R_slope0"] = (vbv - float(wb[0])) / float(wa[0])
        if rep == 0 and xi in (0, 10):
            eps = 1e-5
            lam = float(lam2_deflated(sp.csr_matrix((1 - eps) * a + eps * b), v0=v)[0][0])
            add = (1 - eps) * float(wa[0]) + eps * float(wb[0])
            row["R_slope0_fd"] = (lam / add - 1.0) / eps
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def top_eigs(adj: sp.spmatrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top k eigenpairs of a symmetric adjacency, descending."""
    v0 = np.random.default_rng(1).standard_normal(adj.shape[0])
    lam, vec = spla.eigsh(adj.astype(float), k=k, which="LA", v0=v0, tol=1e-10)
    order = np.argsort(lam)[::-1]
    return lam[order], vec[:, order]


def run_uniform4(n: int, k: int, xi: int, rep: int) -> dict:
    """4-uniform layer at alpha_c(4) + offset."""
    r = 4
    ac = alpha_c_exact(k, r)
    alpha = float(min(max(ac + U4_OFFSETS[xi], 0.0), 0.999))
    ss = np.random.SeedSequence([fr.BASE_SEED, TAG + 1, n, k, xi, rep])
    t0 = time.perf_counter()
    blocks = two_block_partition(n)
    he, m = uniform_layer(blocks, k, alpha, r, seed=ss)
    lam, vec = top_eigs(hyperedge_adjacency(he, n), 3)
    u = np.where(blocks == 0, 1.0, -1.0) / np.sqrt(n)
    return {
        "N": n,
        "k": k,
        "x_index": xi,
        "rep": rep,
        "r": r,
        "alpha_c": ac,
        "offset": float(U4_OFFSETS[xi]),
        "alpha_block": alpha,
        "m_mean": float(m.mean()),
        "m_var": float(m.var()),
        "lam1": float(lam[0]),
        "lam2": float(lam[1]),
        "lam3": float(lam[2]),
        "ov2": float((vec[:, 1] @ u) ** 2),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def run_q3(n: int, xi: int, rep: int) -> dict:
    """Triangles, three equal blocks, k2 = 9: projection of the two leading modes."""
    k2, r = 9, 3
    ac = alpha_c_exact(k2, r)
    alpha = float(ac + Q3_OFFSETS[xi])
    ss = np.random.SeedSequence([fr.BASE_SEED, TAG + 2, n, xi, rep])
    t0 = time.perf_counter()
    blocks = np.repeat(np.arange(3), n // 3)
    he, m = uniform_layer(blocks, k2, alpha, r, seed=ss)
    lam, vec = top_eigs(hyperedge_adjacency(he, n), 4)
    ind = np.stack([(blocks == b).astype(float) for b in range(3)], axis=1)
    ind -= ind.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(ind[:, :2])
    proj = (q.T @ vec[:, 1:3]) ** 2
    return {
        "N": n,
        "x_index": xi,
        "rep": rep,
        "k2": k2,
        "q": 3,
        "alpha_c": ac,
        "offset": float(Q3_OFFSETS[xi]),
        "alpha_block": alpha,
        "m_mean": float(m.mean()),
        "m_var": float(m.var()),
        "lam2": float(lam[1]),
        "lam3": float(lam[2]),
        "lam4": float(lam[3]),
        "ov2": float(proj.sum() / 2.0),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def run(part: str, key: tuple):
    """Dispatch one task; surrogate returns two rows."""
    if part == "surrogate":
        return run_surrogate(*key)
    if part == "eigen":
        return [run_eigen(*key)]
    if part == "uniform4":
        return [run_uniform4(*key)]
    return [run_q3(*key)]


def main() -> int:
    """Run the pending tasks of the requested parts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=list(KEYS), required=True)
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    for part in args.parts:
        done = load_keys(out / f"{part}.csv", KEYS[part], TYPES[part])
        todo = [t for t in tasks_for(part) if t not in done]
        print(f"{part}: {len(todo)} pending", flush=True)
        pending += [(part, t) for t in todo]
    if args.limit:
        pending = pending[: args.limit]
    start = time.perf_counter()
    with Parallel(n_jobs=args.jobs) as par:
        while pending:
            batch, pending = pending[: 8 * args.jobs], pending[8 * args.jobs :]
            res = par(delayed(run)(p, t) for p, t in batch)
            for part in {p for p, _ in batch}:
                rows = [r for (p, _), rr in zip(batch, res, strict=True) if p == part for r in rr]
                append_rows(out / f"{part}.csv", rows)
            print(f"{len(pending)} left, {time.perf_counter() - start:.0f}s elapsed", flush=True)
    print("all tasks done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
