"""Final-quality sweeps for the manuscript figures (homogeneous degrees).

threshold : triadic layer only, for the finite-size behaviour of alpha_c.
            N in {1008, 2016, 4032, 8064, 16128}, k2 in {4, 6, 9, 12, 16, 25},
            alpha = alpha_c(k2) + {-0.10, -0.08, ..., +0.10} with alpha_c the
            hypertree closed form. With homogeneous degrees B = L2 / k2 =
            2 I - A2 / k2 exactly, so the top three eigenpairs of A2 (Lanczos,
            no factorization) give lambda2, lambda3 of B and |<v2(B), u>|.
axis1     : full observables (R, zeta under all four conventions) at N = 4032
            on the pilot grid (k2 as above, alpha on ALPHA_GRID), 8 realizations.
axis2     : misalignment universality at N = 2016: alpha_block in
            {0.7, 0.8, 0.9, 0.98}, k2 in {6, 12, 25}, swapped fraction p on
            0, 0.05, ..., 0.5, 8 realizations; R, zeta, sin^2, the two-mode model
            and the four-cell Ritz bound.

Two further parts refine the grids and run only when named in --parts:

threshold_fine : as threshold, with alpha = alpha_c(k2) + {-0.040, -0.035, ...,
            +0.060} (step 0.005), at the same five sizes, 16, 8, 8, 8, 8
            realizations. The main grid's step of 0.02 is wider than the
            shifts under test (alpha_c_split and the half-overlap point).
axis1_fine : as axis1 at N = 4032, 8 realizations, with alpha = x alpha_c(k2)
            for x = 0.400, 0.425, ..., 0.900 and 0.95, 1.00, ..., 1.30, and
            with the endpoint columns zeta_endpoint_<norm> (the grid-free
            test of sup_s zeta > 0).

k1 = 10, k1_in = 9 throughout. One CSV per part in --out (default
results/final); resumable, finished keys are skipped, rows with unknown
columns are refused. Tasks run realization by realization, cheap first.
Exit 0 when done, 3 when --budget ran out.

    python scripts/final_runs.py --plan
    python scripts/final_runs.py --quick --jobs 4
    python scripts/final_runs.py --jobs 10
    python scripts/final_runs.py --parts threshold --jobs 10
    python scripts/final_runs.py --parts threshold_fine axis1_fine --jobs 10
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
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from hosync.observables import (  # noqa: E402
    S_GRID,
    block_indicator,
    centered_indicator_basis,
    instance_observables,
    normalized_layers,
    residual,
    ritz_lowest,
    two_mode_residual,
)
from hosync.probes.threshold import alpha_c_exact, hyperedge_adjacency  # noqa: E402
from hosync.runner import append_rows, load_keys  # noqa: E402
from hosync.structures import (  # noqa: E402
    ALPHA_GRID,
    higher_order_sbm,
    swap_partition,
    two_block_partition,
)

BASE_SEED = 20261112
K1, K1_IN = 10, 9
K2_VALUES = (4, 6, 9, 12, 16, 25)
OFFSETS = tuple(np.round(np.arange(-0.10, 0.1001, 0.02), 2).tolist())
P_GRID = tuple(np.round(np.arange(0.0, 0.501, 0.05), 2).tolist())
FINE_OFFSETS = tuple(np.round(np.arange(-0.040, 0.0601, 0.005), 3).tolist())
FINE_RATIOS = tuple(
    np.round(
        np.concatenate([np.arange(0.400, 0.9001, 0.025), np.arange(0.95, 1.3001, 0.05)]), 3
    ).tolist()
)
FULL = {
    "threshold_reps": {1008: 16, 2016: 8, 4032: 8, 8064: 4, 16128: 4},
    "threshold_fine_reps": {1008: 16, 2016: 8, 4032: 8, 8064: 8, 16128: 8},
    "axis1_n": 4032,
    "axis1_reps": 8,
    "axis1_k2": K2_VALUES,
    "axis2_n": 2016,
    "axis2_reps": 8,
    "axis2_alpha": (0.7, 0.8, 0.9, 0.98),
    "axis2_k2": (6, 12, 25),
}
QUICK = {
    "threshold_reps": {204: 1},
    "threshold_fine_reps": {204: 1},
    "axis1_n": 204,
    "axis1_reps": 1,
    "axis1_k2": (6,),
    "axis2_n": 204,
    "axis2_reps": 1,
    "axis2_alpha": (0.9,),
    "axis2_k2": (6,),
}
KEYS = {
    "threshold": (("N", "k2", "x_index", "rep"), (int, int, int, int)),
    "axis1": (("N", "k2", "x_index", "rep"), (int, int, int, int)),
    "axis2": (("N", "k2", "alpha_block", "x_index", "rep"), (int, int, float, int, int)),
    "threshold_fine": (("N", "k2", "x_index", "rep"), (int, int, int, int)),
    "axis1_fine": (("N", "k2", "x_index", "rep"), (int, int, int, int)),
}
TAGS = {"threshold": 41, "axis1": 42, "axis2": 43, "threshold_fine": 44, "axis1_fine": 45}
MAIN_PARTS = ("threshold", "axis1", "axis2")


def fine_offsets(quick: bool) -> tuple:
    """Offsets from alpha_c of the fine threshold grid."""
    return FINE_OFFSETS[::10] if quick else FINE_OFFSETS


def fine_ratios(quick: bool) -> tuple:
    """alpha / alpha_c of the fine Axis 1 grid."""
    return FINE_RATIOS[::10] if quick else FINE_RATIOS


def tasks_for(part: str, cfg: dict, quick: bool) -> list[tuple]:
    """Task keys of one part, realization by realization, cheapest first."""
    out = []
    if part in ("threshold", "threshold_fine"):
        offs = (OFFSETS[::5] if quick else OFFSETS) if part == "threshold" else fine_offsets(quick)
        ks = (6,) if quick else K2_VALUES
        for n, reps in sorted(cfg[f"{part}_reps"].items()):
            for rep in range(reps):
                out += [(n, k2, xi, rep) for k2 in ks for xi in range(len(offs))]
    elif part in ("axis1", "axis1_fine"):
        grid = (ALPHA_GRID[::5] if quick else ALPHA_GRID) if part == "axis1" else fine_ratios(quick)
        for rep in range(cfg["axis1_reps"]):
            out += [
                (cfg["axis1_n"], k2, xi, rep) for k2 in cfg["axis1_k2"] for xi in range(len(grid))
            ]
    else:
        ps = P_GRID[::5] if quick else P_GRID
        for rep in range(cfg["axis2_reps"]):
            out += [
                (cfg["axis2_n"], k2, a, xi, rep)
                for a in cfg["axis2_alpha"]
                for k2 in cfg["axis2_k2"]
                for xi in range(len(ps))
            ]
    return out


def run_threshold(n: int, k2: int, xi: int, rep: int, quick: bool) -> dict:
    """Triadic-layer observables near alpha_c."""
    return threshold_row(n, k2, xi, rep, OFFSETS[::5] if quick else OFFSETS, "threshold")


def run_threshold_fine(n: int, k2: int, xi: int, rep: int, quick: bool) -> dict:
    """Triadic-layer observables on the fine grid around alpha_c."""
    return threshold_row(n, k2, xi, rep, fine_offsets(quick), "threshold_fine")


def threshold_row(n: int, k2: int, xi: int, rep: int, offs: tuple, part: str) -> dict:
    """One triadic-layer instance at alpha_c + offs[xi], seeded by the part's tag."""
    ac = alpha_c_exact(k2)
    alpha = float(min(max(ac + offs[xi], 0.0), 1.0))
    ss = np.random.SeedSequence([BASE_SEED, TAGS[part], n, k2, xi, rep])
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), K1, K1_IN, k2, alpha, seed=ss)
    u = block_indicator(h.blocks2)
    a2 = hyperedge_adjacency(h.triangles, n).astype(float)
    v0 = np.random.default_rng(1).standard_normal(n)
    lam, vec = spla.eigsh(a2, k=3, which="LA", v0=v0, tol=1e-10)
    order = np.argsort(lam)[::-1]
    lam, vec = lam[order], vec[:, order]
    m = h.params["k2_in"]
    return {
        "N": n,
        "k2": k2,
        "x_index": xi,
        "rep": rep,
        "alpha_c_closed_form": ac,
        "offset": offs[xi],
        "alpha_block": alpha,
        "m_mean": float(np.mean(m)),
        "m_var": float(np.var(m)),
        "lam1_A2": float(lam[0]),
        "lam2_A2": float(lam[1]),
        "lam3_A2": float(lam[2]),
        "lam2_B": float(2.0 - lam[1] / k2),
        "lam3_B": float(2.0 - lam[2] / k2),
        "ov_B_u2": abs(float(vec[:, 1] @ u)),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def run_axis1(n: int, k2: int, xi: int, rep: int, quick: bool) -> dict:
    """Full observables on the pilot alpha grid."""
    alphas = ALPHA_GRID[::5] if quick else ALPHA_GRID
    alpha = alphas[xi]
    ss = np.random.SeedSequence([BASE_SEED, TAGS["axis1"], n, k2, xi, rep])
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), K1, K1_IN, k2, alpha, seed=ss)
    row = {"N": n, "k2": k2, "x_index": xi, "rep": rep, "alpha_block": alpha}
    row.update(instance_observables(h))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run_axis1_fine(n: int, k2: int, xi: int, rep: int, quick: bool) -> dict:
    """Full observables at alpha = ratio alpha_c, with the endpoint test of sup_s zeta."""
    ratio = fine_ratios(quick)[xi]
    ac = alpha_c_exact(k2)
    alpha = float(ratio * ac)
    ss = np.random.SeedSequence([BASE_SEED, TAGS["axis1_fine"], n, k2, xi, rep])
    t0 = time.perf_counter()
    h = higher_order_sbm(two_block_partition(n), K1, K1_IN, k2, alpha, seed=ss)
    row = {
        "N": n,
        "k2": k2,
        "x_index": xi,
        "rep": rep,
        "alpha_over_alpha_c": ratio,
        "alpha_c_closed_form": ac,
        "alpha_block": alpha,
    }
    row.update(instance_observables(h, endpoint=True))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def run_axis2(n: int, k2: int, alpha: float, xi: int, rep: int, quick: bool) -> dict:
    """Misaligned instance with the two-mode model and the four-cell Ritz bound."""
    ps = P_GRID[::5] if quick else P_GRID
    p = ps[xi]
    ss = np.random.SeedSequence([BASE_SEED, TAGS["axis2"], n, k2, int(round(100 * alpha)), xi, rep])
    s_swap, s_gen = ss.spawn(2)
    t0 = time.perf_counter()
    blocks1 = two_block_partition(n)
    blocks2, moved = swap_partition(blocks1, p, np.random.default_rng(s_swap))
    h = higher_order_sbm(blocks1, K1, K1_IN, k2, alpha, blocks2=blocks2, seed=s_gen)
    obs = instance_observables(h)
    sin2 = 1.0 - obs["ov_A_B"] ** 2
    model = [
        two_mode_residual(obs["lam2_A"], obs["lam3_A"], obs["lam2_B"], obs["lam3_B"], sin2, s)
        for s in S_GRID
    ]
    a, b = normalized_layers(h, "mean")
    ritz = ritz_lowest(a, b, centered_indicator_basis(2 * blocks1 + blocks2), S_GRID)
    r_cell = [
        residual(lam, obs["lam2_A"], obs["lam2_B"], s) for lam, s in zip(ritz, S_GRID, strict=True)
    ]
    row = {
        "N": n,
        "k2": k2,
        "alpha_block": alpha,
        "x_index": xi,
        "rep": rep,
        "p": p,
        "p_realized": 2 * moved / n,
        "sin2_A_B": sin2,
        "R_max_two_mode": float(max(model)),
        "R_max_cell_ritz": float(max(r_cell)),
    }
    row.update(obs)
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


RUNNERS = {
    "threshold": run_threshold,
    "axis1": run_axis1,
    "axis2": run_axis2,
    "threshold_fine": run_threshold_fine,
    "axis1_fine": run_axis1_fine,
}


def main() -> int:
    """Run the pending tasks of the requested parts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=list(RUNNERS), default=list(MAIN_PARTS))
    ap.add_argument("--quick", action="store_true", help="tiny smoke run into results/final_quick")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--budget", type=float, default=12 * 3600.0, help="seconds")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    out = Path(args.out or ("results/final_quick" if args.quick else "results/final"))
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    for part in args.parts:
        fields, types = KEYS[part]
        path = out / f"{part}.csv"
        done = load_keys(path, fields, types)
        tasks = tasks_for(part, cfg, args.quick)
        todo = [t for t in tasks if t not in done]
        print(f"{part}: {len(tasks)} tasks, {len(tasks) - len(todo)} done", flush=True)
        pending += [(part, t) for t in todo]
    if args.plan:
        return 0
    batch_size = args.batch or 2 * args.jobs
    start, last, finished = time.perf_counter(), 0.0, 0
    with Parallel(n_jobs=args.jobs) as par:
        while pending:
            if time.perf_counter() - start + 1.2 * last > args.budget:
                print(f"budget reached, {len(pending)} pending; rerun to resume", flush=True)
                return 3
            batch, pending = pending[:batch_size], pending[batch_size:]
            t0 = time.perf_counter()
            rows = par(delayed(RUNNERS[p])(*t, args.quick) for p, t in batch)
            for part in {p for p, _ in batch}:
                append_rows(
                    out / f"{part}.csv",
                    [r for (p, _), r in zip(batch, rows, strict=True) if p == part],
                )
            last = time.perf_counter() - t0
            finished += len(batch)
            rate = (time.perf_counter() - start) / finished
            print(
                f"{finished} done, {len(pending)} left, last batch {last:.0f}s, "
                f"about {rate * len(pending) / 3600:.1f} h to go ({batch[-1][0]})",
                flush=True,
            )
    print("all tasks done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
