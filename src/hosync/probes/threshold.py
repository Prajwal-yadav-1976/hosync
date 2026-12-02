"""Excess-degree threshold forms and reduced non-backtracking matrices.

The hypertree threshold of the manuscript (Appendix B), written for any
in-block degree distribution. A non-backtracking walk that enters a node
through an in-block hyperedge picks that node with probability proportional
to its in-block degree m and can leave through m - 1 in-block hyperedges, each
with r - 1 members of its own block. Hyperedges from the global matching carry
uncorrelated signs. The informative eigenvalue and the Perron root are

    eta = (r - 1) (<m^2> / <m> - 1),     mu1 = (r - 1) (<k^2> / <k> - 1)

and the spectral threshold is eta^2 = mu1. Exact in-block degrees give
eta = (r - 1)(m - 1); binomial in-block degrees (each hyperedge in-block
independently with probability alpha) give eta = (r - 1) alpha (k - 1);
Poisson degrees give the Kesten-Stigum form of Stephan and Zhu (no "- 1").
All of these are heuristics; none is proven for the exact-degree ensemble.

The generator cannot give every node exactly alpha k in-block hyperedges
when alpha k is not an integer: it gives floor(alpha k) or ceil(alpha k), with
the fraction of ceil nodes fixed by the mean. split_moments, alpha_c_split and
half_overlap_alpha put that two-point distribution into the same formulas
(alpha_c_split solves eta^2 = mu1 with the split moments, half_overlap_alpha
solves the hypertree squared overlap for a given level). alpha_rq is the
alpha at which the Rayleigh quotient of the block indicator, 2 (1 - alpha) in
units of the mean degree, reaches the lower bulk edge of the triadic layer.

reduced_nonbacktracking returns the 2n x 2n matrix of Stephan and Zhu
(Lemma 1, arXiv 2203.07346) whose spectrum is the non-backtracking spectrum
up to trivial eigenvalues, valid for heterogeneous degrees.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq


def size_biased_excess(m) -> float:
    """<m^2> / <m> - 1 for a degree sequence m (NaN if all zero)."""
    m = np.asarray(m, dtype=float)
    s1 = m.sum()
    return float(np.sum(m * m) / s1 - 1.0) if s1 > 0 else float("nan")


def eta_excess(k_in, r: int = 3) -> float:
    """Informative non-backtracking eigenvalue (r - 1)(<m^2>/<m> - 1)."""
    return (r - 1) * size_biased_excess(k_in)


def perron_excess(k, r: int = 3) -> float:
    """Non-backtracking Perron root (r - 1)(<k^2>/<k> - 1) of the configuration model."""
    return (r - 1) * size_biased_excess(k)


def alpha_c_exact(kappa: float, r: int = 3) -> float:
    """Threshold for m = alpha k exactly, kappa = <k^2>/<k>: (r-1)(alpha kappa-1)^2 = kappa-1."""
    return float((1.0 + np.sqrt((kappa - 1.0) / (r - 1))) / kappa)


def alpha_c_binomial(k: float, r: int = 3) -> float:
    """Threshold for independent in-block hyperedges on a k-regular hypertree."""
    return float(1.0 / np.sqrt((r - 1) * (k - 1)))


def alpha_c_poisson(k: float, r: int = 3) -> float:
    """Kesten-Stigum threshold of the Poisson analogue, (r - 1) alpha^2 k = 1."""
    return float(1.0 / np.sqrt((r - 1) * k))


def split_moments(alpha: float, k: float) -> tuple[float, float]:
    """<m> and <m^2> when every node has floor or ceil of alpha k in-block hyperedges."""
    t = float(alpha) * float(k)
    lo = np.floor(t + 1e-12)
    f = max(t - lo, 0.0)
    return t, float((1.0 - f) * lo**2 + f * (lo + 1.0) ** 2)


def split_dispersion(alpha: float, k: float) -> float:
    """Var(m) / <m> of the floor/ceil split, f (1 - f) / (alpha k) with f the ceil fraction."""
    m1, m2 = split_moments(alpha, k)
    return float((m2 - m1 * m1) / m1) if m1 > 0 else float("nan")


def alpha_c_split(k: float, r: int = 3) -> float:
    """Threshold eta^2 = mu1 for the floor/ceil split of the in-block degrees."""
    mu1 = (r - 1) * (k - 1.0)

    def gap(alpha: float) -> float:
        m1, m2 = split_moments(alpha, k)
        return ((r - 1) * (m2 / m1 - 1.0)) ** 2 - mu1

    return float(brentq(gap, 1.0 / k + 1e-9, alpha_c_exact(k, r) + 1e-9, xtol=1e-12))


def half_overlap_alpha(k: float, level: float = 0.25, r: int = 3, split: bool = True) -> float:
    """alpha at which the hypertree squared overlap of the block vector equals level.

    Uses eta = (r - 1)(<m^2>/<m> - 1), mu = (r - 1) <m> and mu1 = (r - 1)(k - 1) in
    |<v, u>|^2 = mu (1 - mu1 / eta^2) eta / ((eta - 1)(eta + r - 1)), with the
    floor/ceil moments when split is true and m = alpha k for every node otherwise.
    """
    mu1 = (r - 1) * (k - 1.0)

    def gap(alpha: float) -> float:
        if split:
            m1, m2 = split_moments(alpha, k)
        else:
            m1, m2 = alpha * k, (alpha * k) ** 2
        eta = (r - 1) * (m2 / m1 - 1.0)
        if eta * eta <= mu1:
            return -level
        mu = (r - 1) * m1
        return mu * (1.0 - mu1 / eta**2) * eta / ((eta - 1.0) * (eta + r - 1)) - level

    lo = alpha_c_split(k, r) if split else alpha_c_exact(k, r)
    return float(brentq(gap, lo, 1.0, xtol=1e-12))


def alpha_rq(k: float, r: int = 3) -> float:
    """alpha where the block indicator's quotient meets the lower bulk edge of L2.

    A fraction 1 - alpha of the hyperedges comes from the global matching, three in
    four of those straddle the blocks, and a straddling triangle adds 8 to u' L2 u
    for the +-1 block indicator u, so u' L2 u / (u' u) = 2 (1 - alpha) k in
    expectation. The lower bulk edge of L2 = 2 K - A2 is 2 k - 1 - 2 sqrt(2 (k - 1)),
    and the two meet at alpha = (1 + 2 sqrt(2 (k - 1))) / (2 k).
    """
    if r != 3:
        raise ValueError("alpha_rq is written for triangles (r = 3)")
    return float((1.0 + 2.0 * np.sqrt(2.0 * (k - 1.0))) / (2.0 * k))


def outlier_from_eta(eta: float, mu1: float, r: int = 3) -> float:
    """Adjacency outlier (r - 2) + eta + mu1 / eta of a regular hypergraph, NaN below threshold."""
    if not np.isfinite(eta) or eta * eta <= mu1:
        return float("nan")
    return float((r - 2) + eta + mu1 / eta)


def hyperedge_adjacency(hyperedges: np.ndarray, n: int) -> sp.csr_matrix:
    """A[i, j] = number of hyperedges holding both i and j, zero diagonal."""
    he = np.asarray(hyperedges, dtype=np.int64)
    r = he.shape[1]
    rows, cols = [], []
    for x in range(r):
        for y in range(r):
            if x != y:
                rows.append(he[:, x])
                cols.append(he[:, y])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()


def reduced_nonbacktracking(hyperedges: np.ndarray, n: int) -> sp.csr_matrix:
    """[[0, D - I], [-(r - 1) I, A - (r - 2) I]] for an r-uniform hypergraph (Stephan-Zhu)."""
    he = np.asarray(hyperedges, dtype=np.int64)
    r = he.shape[1]
    a = hyperedge_adjacency(he, n)
    deg = np.bincount(he.ravel(), minlength=n).astype(float)
    eye = sp.identity(n, format="csr")
    top = sp.hstack([sp.csr_matrix((n, n)), sp.diags(deg - 1.0)])
    bottom = sp.hstack([-(r - 1) * eye, a - (r - 2) * eye])
    return sp.vstack([top, bottom]).tocsr()


def leading_real_eigenvalues(m: sp.spmatrix, k: int = 6, imag_tol: float = 1e-6) -> np.ndarray:
    """Real eigenvalues among the k of largest real part, descending."""
    v0 = np.random.default_rng(0).standard_normal(m.shape[0])
    w = spla.eigs(m, k=k, which="LR", v0=v0, return_eigenvectors=False, maxiter=50 * m.shape[0])
    w = w[np.abs(w.imag) < imag_tol * max(1.0, float(np.abs(w).max()))].real
    return np.sort(w)[::-1]
