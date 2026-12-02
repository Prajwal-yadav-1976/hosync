"""Axis 3: robustness of the spectral results to degree heterogeneity.

Part A (threshold and non-additivity): shared partition (blocks2 = blocks1),
alpha_block on the pilot grid, mean k2 in {6, 12}.
Part B (misalignment): alpha_block = 0.9, mean k2 = 12, a fraction p of nodes
swapped between the triadic blocks.

Six heterogeneity conditions (hosync.structures.heterogeneous): hom, uni2,
poi, nb0.5, nb1.0 with rank-matched pairwise and triadic degrees, and nb1.0
with independent ones. Mean k1 = 10 with 90 percent of pairwise stubs
in-block, minimum degree 3 in both layers. N in {996, 2004}, 8 realizations.

Resumable: rows are appended to results/axis3/instances.csv as batches finish
and finished keys are skipped on restart; generation failures go to
results/axis3/failures.csv. Tasks are ordered realization by realization, so
an interrupted run still holds complete grids with fewer realizations.
Exit code 0 when everything is done, 3 when --budget ran out first.

    python scripts/axis3_heterogeneity.py --quick
    python scripts/axis3_heterogeneity.py --jobs 10
    python scripts/axis3_heterogeneity.py --plan
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from hosync.observables import DENSE_MAX_N  # noqa: E402
from hosync.probes.axis3 import axis3_observables  # noqa: E402
from hosync.structures import (  # noqa: E402
    ALPHA_GRID,
    GenerationError,
    higher_order_sbm,
    swap_partition,
    two_block_partition,
)
from hosync.structures.heterogeneous import heterogeneous_degrees  # noqa: E402

BASE_SEED = 20261108
TAG = 30
K1_MEAN = 10
PAIR_IN = 0.9
CONDITIONS = (
    ("hom", "comono"),
    ("uni2", "comono"),
    ("poi", "comono"),
    ("nb0.5", "comono"),
    ("nb1.0", "comono"),
    ("nb1.0", "indep"),
)
FULL = {
    "N": (996, 2004),
    "reps": 8,
    "A_k2": (6, 12),
    "A_alpha": ALPHA_GRID,
    "B_k2": 12,
    "B_alpha": 0.9,
    "B_p": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
}
QUICK = {
    "N": (204,),
    "reps": 1,
    "A_k2": (6,),
    "A_alpha": (0.0, 0.3, 0.6, 0.98),
    "B_k2": 12,
    "B_alpha": 0.9,
    "B_p": (0.0, 0.3),
}
KEY = ("part", "N", "k2_target", "cond", "x_index", "rep")
MAX_ATTEMPTS = 3


def all_tasks(cfg: dict) -> list[tuple]:
    """(part, N, k2_target, cond, x_index, rep), realization by realization, cheap N first."""
    tasks = []
    for n in cfg["N"]:
        for rep in range(cfg["reps"]):
            for ci in range(len(CONDITIONS)):
                for k2 in cfg["A_k2"]:
                    tasks += [("A", n, k2, ci, xi, rep) for xi in range(len(cfg["A_alpha"]))]
                tasks += [("B", n, cfg["B_k2"], ci, xi, rep) for xi in range(len(cfg["B_p"]))]
    return tasks


def generate(cfg: dict, part: str, n: int, k2: int, ci: int, xi: int, rep: int):
    """The instance of one task key as run_task builds it: (h, attempt) or (None, error)."""
    spec, coupling = CONDITIONS[ci]
    alpha = cfg["A_alpha"][xi] if part == "A" else cfg["B_alpha"]
    p = 0.0 if part == "A" else cfg["B_p"][xi]
    ss = np.random.SeedSequence([BASE_SEED, TAG, ord(part), n, k2, ci, xi, rep])
    last_error = ""
    for attempt, child in enumerate(ss.spawn(MAX_ATTEMPTS)):
        s_deg, s_swap, s_gen = child.spawn(3)
        blocks1 = two_block_partition(n)
        blocks2 = blocks1
        if p > 0:
            blocks2, _ = swap_partition(blocks1, p, np.random.default_rng(s_swap))
        k1, k1_in, k2_arr = heterogeneous_degrees(
            blocks1, K1_MEAN, k2, spec, coupling, PAIR_IN, np.random.default_rng(s_deg)
        )
        try:
            h = higher_order_sbm(blocks1, k1, k1_in, k2_arr, alpha, blocks2=blocks2, seed=s_gen)
        except GenerationError as exc:
            last_error = str(exc)
            continue
        return h, attempt
    return None, last_error


def run_task(cfg: dict, part: str, n: int, k2: int, ci: int, xi: int, rep: int) -> dict:
    """Generate one instance (retrying on GenerationError) and compute its observables."""
    spec, coupling = CONDITIONS[ci]
    alpha = cfg["A_alpha"][xi] if part == "A" else cfg["B_alpha"]
    p = 0.0 if part == "A" else cfg["B_p"][xi]
    ss = np.random.SeedSequence([BASE_SEED, TAG, ord(part), n, k2, ci, xi, rep])
    last_error = ""
    for attempt, child in enumerate(ss.spawn(MAX_ATTEMPTS)):
        s_deg, s_swap, s_gen = child.spawn(3)
        t0 = time.perf_counter()
        blocks1 = two_block_partition(n)
        blocks2 = blocks1
        if p > 0:
            blocks2, _ = swap_partition(blocks1, p, np.random.default_rng(s_swap))
        k1, k1_in, k2_arr = heterogeneous_degrees(
            blocks1, K1_MEAN, k2, spec, coupling, PAIR_IN, np.random.default_rng(s_deg)
        )
        try:
            h = higher_order_sbm(blocks1, k1, k1_in, k2_arr, alpha, blocks2=blocks2, seed=s_gen)
        except GenerationError as exc:
            last_error = str(exc)
            continue
        t1 = time.perf_counter()
        row = {
            "part": part,
            "N": n,
            "k2_target": k2,
            "cond": ci,
            "x_index": xi,
            "rep": rep,
            "spec": spec,
            "coupling": coupling,
            "alpha_block": alpha,
            "p_swap": p,
            "attempt": attempt,
            "solver": "dense" if n <= DENSE_MAX_N else "sparse",
            "gen_seconds": round(t1 - t0, 3),
        }
        row.update(axis3_observables(h))
        row["spec_seconds"] = round(time.perf_counter() - t1, 3)
        return row
    return {
        "part": part,
        "N": n,
        "k2_target": k2,
        "cond": ci,
        "x_index": xi,
        "rep": rep,
        "failed": last_error,
    }


def load_keys(path: Path) -> set[tuple]:
    """Task keys already present in a CSV."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {
            (
                r["part"],
                int(r["N"]),
                int(r["k2_target"]),
                int(r["cond"]),
                int(r["x_index"]),
                int(r["rep"]),
            )
            for r in csv.DictReader(f)
        }


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows with a fixed header (the existing one, or the first row's keys), then fsync."""
    if not rows:
        return
    if path.exists():
        with path.open() as f:
            header = next(csv.reader(f))
        missing = sorted({k for r in rows for k in r} - set(header))
        if missing:
            raise SystemExit(
                f"{path} was written by an older version and lacks columns {missing[:6]}; "
                "use a fresh --out directory"
            )
    else:
        header = list(rows[0].keys())
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def main() -> int:
    """Run pending tasks until done or the time budget is exhausted."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run into results/axis3_quick")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batch", type=int, default=None, help="tasks per batch (default 2 x jobs)")
    ap.add_argument("--budget", type=float, default=12 * 3600.0, help="seconds")
    ap.add_argument("--part", choices=["A", "B"], default=None)
    ap.add_argument("--plan", action="store_true", help="print the task counts and exit")
    args = ap.parse_args()

    cfg = QUICK if args.quick else FULL
    out_dir = Path(args.out or ("results/axis3_quick" if args.quick else "results/axis3"))
    out_dir.mkdir(parents=True, exist_ok=True)
    inst, fail = out_dir / "instances.csv", out_dir / "failures.csv"
    tasks = all_tasks(cfg)
    if args.part:
        tasks = [t for t in tasks if t[0] == args.part]
    done = load_keys(inst) | load_keys(fail)
    pending = [t for t in tasks if t not in done]
    print(
        f"{len(tasks)} tasks, {len(tasks) - len(pending)} done, {len(pending)} pending, "
        f"{args.jobs} jobs",
        flush=True,
    )
    if args.plan:
        for part in ("A", "B"):
            for n in cfg["N"]:
                c = sum(1 for t in tasks if t[0] == part and t[1] == n)
                print(f"  part {part}, N = {n}: {c} instances")
        return 0

    batch_size = args.batch or 2 * args.jobs
    start = time.perf_counter()
    last, finished = 0.0, 0
    with Parallel(n_jobs=args.jobs) as par:
        while pending:
            if time.perf_counter() - start + 1.2 * last > args.budget:
                print(f"budget reached, {len(pending)} pending; rerun to resume", flush=True)
                return 3
            batch, pending = pending[:batch_size], pending[batch_size:]
            t0 = time.perf_counter()
            rows = par(delayed(run_task)(cfg, *t) for t in batch)
            append_rows(inst, [r for r in rows if "failed" not in r])
            append_rows(fail, [r for r in rows if "failed" in r])
            last = time.perf_counter() - t0
            finished += len(batch)
            rate = (time.perf_counter() - start) / finished
            eta_h = rate * len(pending) / 3600.0
            print(
                f"{finished} done this run, {len(pending)} left, last batch {last:.0f}s, "
                f"about {eta_h:.1f} h to go (N = {batch[-1][1]})",
                flush=True,
            )
    print("all tasks done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
