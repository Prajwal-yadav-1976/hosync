"""Per-instance observables for the degree-heterogeneity axis (Axis 3).

On top of hosync.observables.instance_observables (R, zeta under all four
conventions, Fiedler overlaps), each instance records:

- realized degree statistics of both layers and of the in-block triadic
  degrees, and the excess-degree predictions eta_pred, mu1_pred, alpha_c_pred
  of the hypertree threshold (Appendix B of the manuscript);
- the two leading real eigenvalues of the reduced non-backtracking matrix of
  the triadic layer (Stephan-Zhu), the detection side of the threshold;
- localization of the Fiedler vectors of A and B (participation number,
  degree mass) and the screen_flag used on real data;
- R and zeta of the degree-normalized L_sym(s) (variant sumB_sym, the per-node
  version of norm diag) with its own localization screen rw_flag;
- the overlap with the triadic blocks of the random-walk (degree-corrected)
  Fiedler vector of L2 and of the second eigenvector of A2.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from hosync.empirical import degree_corrected_modes, screen_flag
from hosync.observables import (
    block_indicator,
    instance_observables,
    lowest_eigs,
    normalized_layers,
    sym_observables,
)
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian
from hosync.probes.threshold import (
    alpha_c_exact,
    eta_excess,
    hyperedge_adjacency,
    leading_real_eigenvalues,
    perron_excess,
    reduced_nonbacktracking,
)
from hosync.structures import HigherOrderSBM, cross_order_degree_correlation
from hosync.structures.heterogeneous import degree_stats


def _localization(v: np.ndarray, deg: np.ndarray) -> tuple[float, float]:
    return float(1.0 / np.sum(v**4)), float(v**2 @ deg / deg.mean())


def axis3_observables(h: HigherOrderSBM) -> dict:
    """Every Axis 3 observable of one instance as a flat dict."""
    n = h.n_nodes
    out = instance_observables(h)
    k1, k2, m = h.k1(), h.k2(), h.params["k2_in"]
    out.update(degree_stats(k1, "k1"))
    out.update(degree_stats(k2, "k2"))
    out["corr_k1_k2"] = cross_order_degree_correlation(h)
    out["m_mean"] = float(np.mean(m))
    eta_pred, mu1_pred = eta_excess(m), perron_excess(k2)
    out["eta_pred"] = eta_pred
    out["mu1_pred"] = mu1_pred
    out["alpha_c_pred"] = alpha_c_exact(out["k2_kappa"])
    out["detectable_pred"] = bool(eta_pred * eta_pred > mu1_pred)

    w = leading_real_eigenvalues(reduced_nonbacktracking(h.triangles, n), k=6)
    out["nb_perron"] = float(w[0]) if len(w) else float("nan")
    out["nb_second_real"] = float(w[1]) if len(w) > 1 else float("nan")

    a, b = normalized_layers(h, "mean")
    _, va = lowest_eigs(a, 2, vectors=True)
    _, vb = lowest_eigs(b, 2, vectors=True)
    pn_a, dm_a = _localization(va[:, 1], k1.astype(float))
    pn_b, dm_b = _localization(vb[:, 1], k2.astype(float))
    out.update({"pn_v2_A": pn_a, "deg_mass_v2_A": dm_a, "pn_v2_B": pn_b, "deg_mass_v2_B": dm_b})
    out["flag"] = screen_flag(1.0 - out["ov_A_B"] ** 2, pn_a, pn_b, dm_a, dm_b)

    u2 = block_indicator(h.blocks2)
    l1 = pairwise_laplacian(h.edges, n)
    l2 = triadic_laplacian(h.triangles, n)
    dc_b = degree_corrected_modes(l2, 2.0 * k2.astype(float), 1)[:, 0]
    dc_a = degree_corrected_modes(l1, k1.astype(float), 1)[:, 0]
    out["ov_dcB_u2"] = abs(float(dc_b @ u2))
    out["ov_dcA_u1"] = abs(float(dc_a @ block_indicator(h.blocks1)))
    sym = sym_observables(l1, l2)
    rw_a, rw_b = sym.pop("_rw_v2_A"), sym.pop("_rw_v2_B")
    out.update(sym)
    out["rw_ov_A_u1"] = abs(float(rw_a @ block_indicator(h.blocks1)))
    out["rw_ov_B_u2"] = abs(float(rw_b @ u2))
    out["rw_flag"] = screen_flag(
        sym["rw_sin2_A_B"],
        sym["rw_pn_v2_A"],
        sym["rw_pn_v2_B"],
        sym["rw_deg_mass_v2_A"],
        sym["rw_deg_mass_v2_B"],
    )

    a2 = hyperedge_adjacency(h.triangles, n)
    v0 = np.random.default_rng(1).standard_normal(n)
    lam, vec = spla.eigsh(a2.astype(float), k=2, which="LA", v0=v0, tol=1e-8)
    order = np.argsort(lam)[::-1]
    out["lam2_A2"] = float(lam[order][1])
    out["ov_A2_u2"] = abs(float(vec[:, order][:, 1] @ u2))
    return out
