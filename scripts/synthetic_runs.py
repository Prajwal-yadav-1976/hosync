"""Synthetic sweeps with grid-free maxima, robustness checks and heterogeneity.

Every part regenerates its hypergraphs from the seeds of the original runs where
those exist, and records lam2_A, lam2_B so the instances can be checked against
docs/final_runs/raw. Maxima over the mixing weight are exact (bounded Brent
search on quasi-concave functions, hosync.observables.exact), the endpoint test
is stored in every instance, and no Fiedler vector is needed after the run.

shared     : axis1 and axis1_fine of scripts/final_runs.py (N = 4032, 2400 instances)
misaligned : axis2 of scripts/final_runs.py (N = 2016, 1056 instances), with the
             four-cell Ritz bound maximized exactly as well
robust_N   : k1 = 10, k1_in = 9 at N in {2016, 8064}, k2 in {4, 6, 9, 12, 16, 25},
             alpha = x alpha_c for x in {0, 0.2, ..., 1.0} and alpha = 0.98, 4 realizations
robust_k1  : (k1, k1_in) in {(8, 7), (12, 10), (20, 15), (20, 18), (10, 7), (10, 5), (10, 3)}
             at N = 4032, same k2 and alpha grid, 4 realizations. With k1 - k1_in global
             stubs the pairwise blocks are detectable iff (k1_in - 1)^2 > k1 - 1, so
             (10, 3) has undetectable pairwise communities: a negative control
robust_mis : the six detectable (k1, k1_in) above at N = 2016, alpha in {0.8, 0.9},
             k2 = 12, p in {0, 0.1, ..., 0.5}, 4 realizations
hetero     : Axis 3 of scripts/axis3_heterogeneity.py (4608 instances, same seeds)
             with the random-walk normalized mixture N(s) in place of L_sym(s)

    python scripts/synthetic_runs.py --parts shared misaligned --jobs 2
    python scripts/synthetic_runs.py --parts robust_N robust_k1 robust_mis --jobs 2
    python scripts/synthetic_runs.py --parts hetero --jobs 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import axis3_heterogeneity as ax3  # noqa: E402
import final_runs as fr  # noqa: E402
from hosync.empirical import screen_flag  # noqa: E402
from hosync.observables import (  # noqa: E402
    block_indicator,
    centered_indicator_basis,
    normalized_layers,
)
from hosync.observables.exact import (  # noqa: E402
    exact_sup_observables,
    ritz_sup_residual,
    rw_observables,
)
from hosync.probes.threshold import alpha_c_exact  # noqa: E402
from hosync.runner import append_rows, load_keys  # noqa: E402
from hosync.structures import (  # noqa: E402
    ALPHA_GRID,
    higher_order_sbm,
    swap_partition,
    two_block_partition,
)

TAG_ROBUST = 46
X_ROBUST = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
PAIR_CONFIGS = ((8, 7), (12, 10), (20, 15), (20, 18), (10, 7), (10, 5), (10, 3))
MIS_P = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
KEYS = {
    "shared": ("grid", "N", "k2", "x_index", "rep"),
    "misaligned": ("N", "k2", "alpha_block", "x_index", "rep"),
    "robust_N": ("N", "k1", "k1_in", "k2", "x_index", "rep"),
    "robust_k1": ("N", "k1", "k1_in", "k2", "x_index", "rep"),
    "robust_mis": ("N", "k1", "k1_in", "k2", "alpha_block", "x_index", "rep"),
    "hetero": ("part", "N", "k2_target", "cond", "x_index", "rep"),
}
TYPES = {
    "shared": (str, int, int, int, int),
    "misaligned": (int, int, float, int, int),
    "robust_N": (int, int, int, int, int, int),
    "robust_k1": (int, int, int, int, int, int),
    "robust_mis": (int, int, int, int, float, int, int),
    "hetero": (str, int, int, int, int, int),
}


def robust_alphas(k2: int) -> list[float]:
    """alpha = x alpha_c(k2) for X_ROBUST, then alpha = 0.98."""
    ac = alpha_c_exact(k2)
    return [float(x * ac) for x in X_ROBUST] + [0.98]


def tasks_for(part: str) -> list[tuple]:
    """Task keys of one part, realization by realization."""
    out: list[tuple] = []
    if part == "shared":
        for rep in range(8):
            out += [("coarse", 4032, k2, xi, rep) for k2 in fr.K2_VALUES for xi in range(21)]
            out += [
                ("fine", 4032, k2, xi, rep)
                for k2 in fr.K2_VALUES
                for xi in range(len(fr.FINE_RATIOS))
            ]
    elif part == "misaligned":
        for rep in range(8):
            out += [
                (2016, k2, a, xi, rep)
                for a in (0.7, 0.8, 0.9, 0.98)
                for k2 in (6, 12, 25)
                for xi in range(len(fr.P_GRID))
            ]
    elif part == "robust_N":
        for rep in range(4):
            for n in (2016, 8064):
                out += [(n, 10, 9, k2, xi, rep) for k2 in fr.K2_VALUES for xi in range(7)]
    elif part == "robust_k1":
        for rep in range(4):
            for k1, k1_in in PAIR_CONFIGS:
                out += [(4032, k1, k1_in, k2, xi, rep) for k2 in fr.K2_VALUES for xi in range(7)]
    elif part == "robust_mis":
        for rep in range(4):
            for k1, k1_in in PAIR_CONFIGS[:6]:
                out += [
                    (2016, k1, k1_in, 12, a, xi, rep)
                    for a in (0.8, 0.9)
                    for xi in range(len(MIS_P))
                ]
    elif part == "hetero":
        out = [(t[0], t[1], t[2], t[3], t[4], t[5]) for t in ax3.all_tasks(ax3.FULL)]
    return out


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_shared(grid: str, n: int, k2: int, xi: int, rep: int) -> dict:
    """One shared-partition instance with the seeds of axis1 / axis1_fine."""
    if grid == "coarse":
        alpha = ALPHA_GRID[xi]
        ss = np.random.SeedSequence([fr.BASE_SEED, fr.TAGS["axis1"], n, k2, xi, rep])
    else:
        alpha = float(fr.FINE_RATIOS[xi] * alpha_c_exact(k2))
        ss = np.random.SeedSequence([fr.BASE_SEED, fr.TAGS["axis1_fine"], n, k2, xi, rep])
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), fr.K1, fr.K1_IN, k2, alpha, seed=ss)
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    u = block_indicator(h.blocks2)
    row = {"grid": grid, "N": n, "k2": k2, "x_index": xi, "rep": rep, "alpha_block": alpha}
    row["alpha_over_alpha_c"] = alpha / alpha_c_exact(k2)
    row["ov_A_u1"] = abs(float(obs["_va"] @ block_indicator(h.blocks1)))
    row["ov_B_u2"] = abs(float(obs["_vb"] @ u))
    row["ov_A_B"] = abs(float(obs["_va"] @ obs["_vb"]))
    row["rq_B_u2"] = float(u @ (b @ u))
    row.update(_clean(obs))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run_misaligned(n: int, k2: int, alpha: float, xi: int, rep: int) -> dict:
    """One misaligned instance with the seeds of axis2, plus the exact four-cell bound."""
    p = fr.P_GRID[xi]
    ss = np.random.SeedSequence(
        [fr.BASE_SEED, fr.TAGS["axis2"], n, k2, int(round(100 * alpha)), xi, rep]
    )
    s_swap, s_gen = ss.spawn(2)
    t0 = time.perf_counter()
    blocks1 = two_block_partition(n)
    blocks2, moved = swap_partition(blocks1, p, np.random.default_rng(s_swap))
    h = higher_order_sbm(blocks1, fr.K1, fr.K1_IN, k2, alpha, blocks2=blocks2, seed=s_gen)
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    basis = centered_indicator_basis(2 * blocks1 + blocks2)
    row = {"N": n, "k2": k2, "alpha_block": alpha, "x_index": xi, "rep": rep, "p": p}
    row["p_realized"] = 2 * moved / n
    row["sin2_A_B"] = 1.0 - float(obs["_va"] @ obs["_vb"]) ** 2
    row["R_sup_cell_ritz"] = ritz_sup_residual(a, b, basis, obs["lam2_A"], obs["lam2_B"])
    row.update(_clean(obs))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run_robust(part: str, n: int, k1: int, k1_in: int, k2: int, xi: int, rep: int) -> dict:
    """Shared-partition instance at other pairwise parameters or sizes."""
    alpha = robust_alphas(k2)[xi]
    ss = np.random.SeedSequence([fr.BASE_SEED, TAG_ROBUST, n, k1, k1_in, k2, xi, rep])
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), k1, k1_in, k2, alpha, seed=ss)
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    row = {"N": n, "k1": k1, "k1_in": k1_in, "k2": k2, "x_index": xi, "rep": rep}
    row["alpha_block"] = alpha
    row["alpha_over_alpha_c"] = alpha / alpha_c_exact(k2)
    row["ov_A_u1"] = abs(float(obs["_va"] @ block_indicator(h.blocks1)))
    row["ov_A_B"] = abs(float(obs["_va"] @ obs["_vb"]))
    row.update(_clean(obs))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run_robust_mis(n: int, k1: int, k1_in: int, k2: int, alpha: float, xi: int, rep: int) -> dict:
    """Misaligned instance at other pairwise parameters."""
    p = MIS_P[xi]
    ss = np.random.SeedSequence(
        [fr.BASE_SEED, TAG_ROBUST + 1, n, k1, k1_in, k2, int(round(100 * alpha)), xi, rep]
    )
    s_swap, s_gen = ss.spawn(2)
    t0 = time.perf_counter()
    blocks1 = two_block_partition(n)
    blocks2, _ = swap_partition(blocks1, p, np.random.default_rng(s_swap))
    h = higher_order_sbm(blocks1, k1, k1_in, k2, alpha, blocks2=blocks2, seed=s_gen)
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    row = {"N": n, "k1": k1, "k1_in": k1_in, "k2": k2, "alpha_block": alpha, "x_index": xi}
    row.update({"rep": rep, "p": p, "sin2_A_B": 1.0 - float(obs["_va"] @ obs["_vb"]) ** 2})
    row.update(_clean(obs))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def _loc(v: np.ndarray, deg: np.ndarray) -> tuple[float, float]:
    return float(1.0 / np.sum(v**4)), float(v**2 @ deg / deg.mean())


def run_hetero(part: str, n: int, k2: int, ci: int, xi: int, rep: int) -> dict:
    """Axis 3 instance (same seeds) with mean-normalized exact sup and N(s)."""
    t0 = time.perf_counter()
    h, attempt = ax3.generate(ax3.FULL, part, n, k2, ci, xi, rep)
    spec, coupling = ax3.CONDITIONS[ci]
    row = {"part": part, "N": n, "k2_target": k2, "cond": ci, "x_index": xi, "rep": rep}
    row.update({"spec": spec, "coupling": coupling})
    if h is None:
        row["status"] = f"generation failed: {attempt}"
        return row
    row["status"], row["attempt"] = "ok", attempt
    row["alpha_block"] = ax3.FULL["A_alpha"][xi] if part == "A" else ax3.FULL["B_alpha"]
    row["p"] = 0.0 if part == "A" else ax3.FULL["B_p"][xi]
    k1, k2a = h.k1().astype(float), h.k2().astype(float)
    row["corr_k1_k2"] = float(np.corrcoef(k1, k2a)[0, 1]) if np.ptp(k1) and np.ptp(k2a) else 1.0
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    va, vb = obs.pop("_va"), obs.pop("_vb")
    pn_a, dm_a = _loc(va, k1)
    pn_b, dm_b = _loc(vb, k2a)
    sin2 = 1.0 - float(va @ vb) ** 2
    row.update({"sin2_A_B": sin2, "pn_v2_A": pn_a, "pn_v2_B": pn_b})
    row.update({"deg_mass_v2_A": dm_a, "deg_mass_v2_B": dm_b})
    row["flag"] = screen_flag(sin2, pn_a, pn_b, dm_a, dm_b)
    row.update(_clean(obs))
    rw = rw_observables(a, b)
    row.update(_clean(rw))
    row["N_flag"] = screen_flag(
        rw["N_sin2_A_B"],
        rw["N_pn_v2_A"],
        rw["N_pn_v2_B"],
        rw["N_deg_mass_v2_A"],
        rw["N_deg_mass_v2_B"],
    )
    d1, d2 = np.sqrt(k1), np.sqrt(2.0 * k2a)
    row["ground_cos"] = float((d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2)))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run(part: str, key: tuple) -> dict:
    """Dispatch one task."""
    if part == "shared":
        return run_shared(*key)
    if part == "misaligned":
        return run_misaligned(*key)
    if part in ("robust_N", "robust_k1"):
        return run_robust(part, *key)
    if part == "robust_mis":
        return run_robust_mis(*key)
    return run_hetero(*key)


def main() -> int:
    """Run the pending tasks of the requested parts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=list(KEYS), required=True)
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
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
            rows = par(delayed(run)(p, t) for p, t in batch)
            for part in {p for p, _ in batch}:
                mine = [r for (p, _), r in zip(batch, rows, strict=True) if p == part]
                append_rows(out / f"{part}.csv", [r for r in mine if r.get("status", "ok") == "ok"])
                append_rows(
                    out / f"{part}_failures.csv", [r for r in mine if r.get("status", "ok") != "ok"]
                )
            print(f"{len(pending)} left, {time.perf_counter() - start:.0f}s elapsed", flush=True)
    print("all tasks done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
