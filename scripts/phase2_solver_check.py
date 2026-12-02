"""Time the eigen-solvers on the first null sample of a Phase 2 dataset and compare results.

python scripts/phase2_solver_check.py tags-math-sx both 600
"""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import empirical_screen as rev  # noqa: E402
import hosync.observables.exact as ex  # noqa: E402
import phase2_empirical as p2  # noqa: E402
import realdata_null as rn  # noqa: E402

KEYS = ("R_sup", "zeta_sup_mean", "zeta_sup_diag", "N_R_sup", "N_zeta_sup", "sin2_A_B")


class Timeout(Exception):
    """Raised when a solver exceeds its time budget."""


def alarm(signum, frame):
    """Signal handler for the time budget."""
    raise Timeout


def run(tl, solver: str, budget: int) -> dict | None:
    """observe(tl) with the given solver, or None if it exceeds the budget."""
    ex.SOLVER, ex.FALLBACKS[0] = solver, 0
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(budget)
    t0 = time.time()
    try:
        obs = rev.observe(tl)
    except Timeout:
        print(f"{solver:13s} exceeded {budget}s", flush=True)
        return None
    finally:
        signal.alarm(0)
    print(f"{solver:13s} {time.time() - t0:7.1f}s  fallbacks {ex.FALLBACKS[0]}", flush=True)
    return obs


def main() -> None:
    """Observed core and first null sample, three solvers."""
    name, mode, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
    counts, _ = p2.counts_from_xgi(p2.load_xgi_cached(name))
    tl = p2.build_two_layer(counts, None, weighted=False, min_k2=3)
    rng = np.random.default_rng([20261109, 3, len(mode), sum(map(ord, name))])
    null = rn.rewire(tl, mode, rng)
    print(
        "null connected:",
        p2.connected(null.n_nodes, null.edges),
        p2.connected(null.n_nodes, null.triangles),
    )
    for label, inst in (("observed", tl), (f"{mode} null sample 0", null)):
        print("--", label, flush=True)
        res = {s: run(inst, s, budget) for s in ("hybrid", "shift_invert", "lanczos")}
        ref = res["hybrid"]
        for s, obs in res.items():
            if obs is not None and ref is not None:
                print(s, "  ".join(f"{k}={obs[k]:.9g}" for k in KEYS))


if __name__ == "__main__":
    main()
