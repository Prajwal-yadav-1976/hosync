"""Rayleigh quotients on A of the extreme eigenvectors of B (Sec. IV D, endpoint test of Q).

For k2 in {4, 9, 25} and the first, third and fifth alpha of the grid at or below
alpha_c (realization 0 of the shared-partition runs at N = 4032), writes
docs/phase1/eigenratio_rq_check.csv with v_B' A v_B, lambda_2(B), v_N' A v_N and
lambda_N(B), v_B and v_N the eigenvectors of lambda_2(B) and lambda_N(B).

    python scripts/phase1_rq_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))

import final_runs as fr  # noqa: E402
import phase1_runs as pr  # noqa: E402
from hosync.observables.exact import lam2_deflated  # noqa: E402
from hosync.probes.threshold import alpha_c_exact  # noqa: E402
from hosync.structures import ALPHA_GRID, two_block_partition  # noqa: E402
from hosync.structures.sbm import higher_order_sbm  # noqa: E402


def main() -> None:
    """Eight instances, one row each."""
    rows = []
    n, rep = 4032, 0
    for k2 in (4, 9, 25):
        for xi in (0, 2, 4):
            alpha = ALPHA_GRID[xi]
            if alpha > alpha_c_exact(k2):
                continue
            ss = np.random.SeedSequence([fr.BASE_SEED, fr.TAGS["axis1"], n, k2, xi, rep])
            h = higher_order_sbm(two_block_partition(n), fr.K1, fr.K1_IN, k2, alpha, seed=ss)
            a, b = (sp.csr_matrix(x) for x in pr.normalized_layers(h, "mean"))
            wb, vb = lam2_deflated(b, k=1)
            wn, vn = spla.eigsh(b, k=1, which="LA")
            vb, vn = vb[:, 0], vn[:, 0]
            rows.append(
                {
                    "k2": k2,
                    "alpha_block": alpha,
                    "vB_A_vB": float(vb @ (a @ vb)),
                    "lam2_B": float(wb[0]),
                    "vN_A_vN": float(vn @ (a @ vn)),
                    "lamN_B": float(wn[0]),
                }
            )
    d = pd.DataFrame(rows)
    d.to_csv("docs/phase1/eigenratio_rq_check.csv", index=False, float_format="%.6g")
    print(d.round(4).to_string())


if __name__ == "__main__":
    main()
