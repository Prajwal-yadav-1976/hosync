"""Random-matrix probes of the projected triadic adjacency A2 and the triadic Laplacian L2.

Conventions follow docs/notation.md: A2[i, j] counts the triangles holding both i and j,
L2 = 2 K2 - A2, and B = L2 / K2_bar is the triadic layer of the multiorder Laplacian under
norm "mean". r is the hyperedge size (r = 3 for triangles), k2 the number of triangles per
node, and rho = (r - 1)(k2 - 1). With homogeneous degrees every node has the same k2, so
L2 = 2 k2 I - A2 exactly and B shares its eigenvectors with A2.

Two families of closed forms are kept side by side. Both are hypotheses under test.

bbp  : the forms stated in the task. Outlier at mu + rho / mu and squared overlap
       1 - rho / mu^2 once mu > sqrt(rho), with mu = u^T A2 u.
tree : a candidate from the (k2, r)-regular hypertree. The informative non-backtracking
       eigenvalue is eta = mu - (r - 1); the exact Ihara-Bass map of regular hypergraphs gives
       the adjacency outlier (r - 2) + eta + rho / eta, and the residue of u^T G(z) u on the
       hypertree gives the squared overlap (1 - rho / eta^2) eta / (eta - 1), both for
       eta > sqrt(rho). An optional dispersion D of the in-block degrees shifts eta by
       (r - 1) D.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from hosync.observables import block_indicator, lowest_eigs, normalized_layers, triadic_laplacian
from hosync.structures import ALPHA_GRID, HigherOrderSBM, higher_order_sbm, two_block_partition

R_TRI = 3
K1, K1_IN = 10, 9
K2_VALUES = (4, 6, 9, 12, 16, 25)
REPS = {504: 8, 996: 8, 2004: 4}
BASE_SEED = 20261104
PILOT_TAG = 6
FINE_TAG = 7
FINE_GRID = tuple(np.round(np.arange(0.0, 0.951, 0.01), 2).tolist()) + (0.98,)
TW1_MEAN = -1.2065335745820
TW1_SD = 1.2679803657
EDGE_EPS = 1e-6


def rho(k2: float, r: int = R_TRI) -> float:
    """Branching factor (r - 1)(k2 - 1) of non-backtracking walks on the hypertree."""
    return (r - 1) * (k2 - 1)


def bulk_edges(k2: float, r: int = R_TRI) -> tuple[float, float]:
    """Hypothesized bulk support (r - 2) -/+ 2 sqrt((r - 1)(k2 - 1)) of A2."""
    half = 2.0 * np.sqrt(rho(k2, r))
    return r - 2 - half, r - 2 + half


def triadic_adjacency(triangles: np.ndarray, n: int) -> sp.csr_matrix:
    """Projected triadic adjacency A2 = diag(L2) - L2, so A2[i, j] counts shared triangles."""
    lap = triadic_laplacian(triangles, n)
    return (sp.diags(lap.diagonal()) - lap).tocsr()


def hypertree_tau(z, k2: float, r: int = R_TRI) -> np.ndarray:
    """Decaying root of rho tau^2 - (z - r + 2) tau + 1 = 0.

    On the (k2, r)-regular hypertree the resolvent obeys G_ij = tau^t G_ii with t the number
    of hyperedges between i and j, and tau = 1 / eta with eta the Ihara-Bass partner of z.
    """
    z = np.asarray(z, dtype=complex)
    p = rho(k2, r)
    b = z - (r - 2)
    disc = np.sqrt(b * b - 4.0 * p)
    t1 = (b - disc) / (2.0 * p)
    t2 = (b + disc) / (2.0 * p)
    return np.where(np.abs(t1) <= np.abs(t2), t1, t2)


def hypertree_g0(z, k2: float, r: int = R_TRI) -> np.ndarray:
    """Diagonal resolvent G_ii(z) = 1 / (z - k2 (r - 1) tau) of the hypertree adjacency."""
    z = np.asarray(z, dtype=complex)
    return 1.0 / (z - k2 * (r - 1) * hypertree_tau(z, k2, r))


def hypertree_density(lam, k2: float, r: int = R_TRI, eps: float = 1e-12) -> np.ndarray:
    """Spectral density of the hypertree adjacency, the hypergraph Kesten-McKay law."""
    z = np.asarray(lam, dtype=float) + 1j * eps
    return -np.imag(hypertree_g0(z, k2, r)) / np.pi


def hypertree_cdf(k2: float, r: int = R_TRI, num: int = 40001) -> tuple[np.ndarray, np.ndarray]:
    """Grid on the bulk support and the cumulative hypertree measure on it."""
    lo, hi = bulk_edges(k2, r)
    x = np.linspace(lo, hi, num)
    f = hypertree_density(x, k2, r)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    return x, cdf / cdf[-1]


def ks_to_hypertree(eigs: np.ndarray, k2: float, r: int = R_TRI) -> float:
    """Kolmogorov-Smirnov distance between an empirical spectrum and the hypertree law."""
    x, cdf = hypertree_cdf(k2, r)
    e = np.sort(np.asarray(eigs, dtype=float))
    model = np.interp(e, x, cdf, left=0.0, right=1.0)
    m = len(e)
    upper = np.arange(1, m + 1) / m - model
    lower = model - np.arange(0, m) / m
    return float(max(upper.max(), lower.max()))


def edge_amplitude(k2: float, r: int = R_TRI, upper: bool = True) -> float:
    """Coefficient C of the square-root edge, density ~ C sqrt(distance to the edge)."""
    lo, hi = bulk_edges(k2, r)
    x = hi - EDGE_EPS if upper else lo + EDGE_EPS
    return float(hypertree_density(x, k2, r) / np.sqrt(EDGE_EPS))


def tw_scale(n: int, k2: float, r: int = R_TRI, upper: bool = True) -> float:
    """Tracy-Widom length (pi C N)^(-2/3) at a square-root edge of amplitude C."""
    return float((np.pi * edge_amplitude(k2, r, upper) * n) ** (-2.0 / 3.0))


def ihara_bass_eta(lam, k2: float, r: int = R_TRI) -> np.ndarray:
    """Larger root of eta^2 - (lam - r + 2) eta + rho = 0; NaN for lam inside the bulk."""
    b = np.asarray(lam, dtype=float) - (r - 2)
    disc = b * b - 4.0 * rho(k2, r)
    root = np.sqrt(np.where(disc >= 0, disc, np.nan))
    return np.where(b > 0, 0.5 * (b + root), np.nan)


def hypergraph_nonbacktracking(triangles: np.ndarray, n: int) -> sp.csr_matrix:
    """Non-backtracking operator on node-hyperedge incidences (Angelini et al. 2015).

    Entry ((v, e), (w, f)) is 1 when w lies in e, w differs from v, and f differs from e
    and contains w.
    """
    tri = np.asarray(triangles, dtype=np.int64)
    inc_node = tri.ravel()
    inc_edge = np.repeat(np.arange(len(tri)), tri.shape[1])
    index = {(int(v), int(e)): i for i, (v, e) in enumerate(zip(inc_node, inc_edge, strict=True))}
    by_node: list[list[int]] = [[] for _ in range(n)]
    for v, e in zip(inc_node, inc_edge, strict=True):
        by_node[int(v)].append(int(e))
    rows, cols = [], []
    for (v, e), i in index.items():
        for w in tri[e]:
            w = int(w)
            if w == v:
                continue
            for f in by_node[w]:
                if f != e:
                    rows.append(i)
                    cols.append(index[(w, f)])
    m = len(index)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))


def bbp_mu_threshold(k2: float, r: int = R_TRI) -> float:
    """Signal at which the stated BBP form detaches: mu = sqrt((r - 1)(k2 - 1))."""
    return float(np.sqrt(rho(k2, r)))


def bbp_outlier(mu, k2: float, r: int = R_TRI) -> np.ndarray:
    """Stated hypothesis: outlier at mu + rho / mu for mu above threshold, NaN below."""
    mu = np.asarray(mu, dtype=float)
    p = rho(k2, r)
    safe = np.where(mu > np.sqrt(p), mu, np.nan)
    return safe + p / safe


def bbp_overlap(mu, k2: float, r: int = R_TRI) -> np.ndarray:
    """Stated hypothesis: |<v, u>|^2 = 1 - rho / mu^2 above threshold, 0 below."""
    mu = np.asarray(mu, dtype=float)
    p = rho(k2, r)
    return np.where(mu > np.sqrt(p), 1.0 - p / np.where(mu > 0, mu, 1.0) ** 2, 0.0)


def bbp_alpha_c_regular(k2: float, r: int = R_TRI) -> float:
    """Stated threshold with mu = (r - 1) alpha_block k2, the expected signal at alpha_block."""
    return float(np.sqrt(rho(k2, r)) / ((r - 1) * k2))


def tree_eta(mu, r: int = R_TRI, dispersion=0.0) -> np.ndarray:
    """Candidate informative non-backtracking eigenvalue eta = mu - (r - 1)(1 - D).

    D = Var(k2_in) / mean(k2_in) is the dispersion of the in-block triadic degrees; the
    generator's floor/ceil split makes it at most 1 / (4 mean(k2_in)), and D = 0 when every
    node has the same in-block degree.
    """
    return np.asarray(mu, dtype=float) - (r - 1) * (1.0 - np.asarray(dispersion, dtype=float))


def tree_mu_threshold(k2: float, r: int = R_TRI, dispersion: float = 0.0) -> float:
    """Signal at which the tree candidate detaches: eta = sqrt(rho)."""
    return float((r - 1) * (1.0 - dispersion) + np.sqrt(rho(k2, r)))


def tree_outlier(mu, k2: float, r: int = R_TRI, dispersion=0.0) -> np.ndarray:
    """Tree candidate: outlier (r - 2) + eta + rho / eta for eta above sqrt(rho), NaN below."""
    p = rho(k2, r)
    eta = tree_eta(mu, r, dispersion)
    safe = np.where(eta > np.sqrt(p), eta, np.nan)
    return (r - 2) + safe + p / safe


def tree_overlap(mu, k2: float, r: int = R_TRI, dispersion=0.0) -> np.ndarray:
    """Tree candidate: |<v, u>|^2 = mu (1 - rho / eta^2) eta / ((eta - 1)(eta + r - 1)).

    The residue of mu G0 tau / (1 - eta tau) at the outlier; with D = 0 it reduces to
    (1 - rho / eta^2) eta / (eta - 1). Zero below threshold.
    """
    p = rho(k2, r)
    mu = np.asarray(mu, dtype=float)
    eta = tree_eta(mu, r, dispersion)
    above = eta > np.sqrt(p)
    safe = np.where(above, eta, 2.0 * np.sqrt(p) + 2.0)
    val = mu * (1.0 - p / safe**2) * safe / ((safe - 1.0) * (safe + r - 1))
    return np.where(above, val, 0.0)


def tree_alpha_c_regular(k2: float, r: int = R_TRI) -> float:
    """Tree threshold with mu = (r - 1) alpha_block k2: alpha_c = (1 + sqrt(rho) / (r - 1)) / k2."""
    return float((1.0 + np.sqrt(rho(k2, r)) / (r - 1)) / k2)


def tree_u_measure(
    lam, mu: float, k2: float, r: int = R_TRI, dispersion: float = 0.0, eps: float = 1e-9
) -> np.ndarray:
    """Continuous part of the spectral measure of u, -Im[G0 (1 + mu tau / (1 - eta tau))] / pi."""
    z = np.asarray(lam, dtype=float) + 1j * eps
    tau = hypertree_tau(z, k2, r)
    g0 = hypertree_g0(z, k2, r)
    eta = float(tree_eta(mu, r, dispersion))
    return -np.imag(g0 * (1.0 + mu * tau / (1.0 - eta * tau))) / np.pi


def tree_u_peak(mu: float, k2: float, r: int = R_TRI, num: int = 4001) -> float:
    """Eigenvalue at which the continuous tree measure of u peaks inside the bulk."""
    lo, hi = bulk_edges(k2, r)
    x = np.linspace(lo, hi, num)[1:-1]
    return float(x[np.argmax(tree_u_measure(x, mu, k2, r))])


def instance_seed(n: int, k2: int, alpha: float, rep: int) -> np.random.SeedSequence:
    """Seed identical to the Axis 1 pilot on ALPHA_GRID points, a separate stream elsewhere."""
    a = round(float(alpha), 2)
    if a in ALPHA_GRID:
        return np.random.SeedSequence([BASE_SEED, PILOT_TAG, n, k2, ALPHA_GRID.index(a), rep])
    return np.random.SeedSequence([BASE_SEED, FINE_TAG, n, k2, int(round(100 * a)), rep])


def make_instance(n: int, k2: int, alpha: float, rep: int) -> HigherOrderSBM:
    """Two-block instance with the pilot's pairwise layer (k1 = 10, k1_in = 9)."""
    seed = instance_seed(n, k2, alpha, rep)
    return higher_order_sbm(two_block_partition(n), K1, K1_IN, k2, alpha, seed=seed)


def _homogeneous_k2(h: HigherOrderSBM) -> int:
    k2 = h.k2()
    if np.ptp(k2):
        raise ValueError("probe assumes homogeneous triadic degrees")
    return int(k2[0])


def bulk_observables(h: HigherOrderSBM, r: int = R_TRI) -> tuple[dict, np.ndarray]:
    """Item 1 observables of one instance and the full ascending spectrum of A2."""
    n = h.n_nodes
    k2 = _homogeneous_k2(h)
    a2 = triadic_adjacency(h.triangles, n).toarray()
    l2 = triadic_laplacian(h.triangles, n).toarray()
    wa = sla.eigvalsh(a2)
    wl = sla.eigvalsh(l2)
    lo, hi = bulk_edges(k2, r)
    nontrivial = wa[:-1]
    out = {
        "lam1_A2": float(wa[-1]),
        "lam2_A2": float(wa[-2]),
        "lam3_A2": float(wa[-3]),
        "lammin_A2": float(wa[0]),
        "lammin2_A2": float(wa[1]),
        "lam1_L2": float(wl[0]),
        "lam2_L2": float(wl[1]),
        "lammax_L2": float(wl[-1]),
        "lam2_B": float(wl[1] / k2),
        "l2_identity_err": float(np.max(np.abs(np.sort(2.0 * k2 - wa) - wl))),
        "n_above_upper_edge": int(np.sum(nontrivial > hi)),
        "n_below_lower_edge": int(np.sum(nontrivial < lo)),
        "ks_hypertree": ks_to_hypertree(nontrivial, k2, r),
    }
    return out, wa


def outlier_observables(
    h: HigherOrderSBM, r: int = R_TRI, measure_bins: np.ndarray | None = None
) -> tuple[dict, np.ndarray | None]:
    """Items 2 and 3 observables of one instance, plus the binned spectral measure of u.

    Squared overlaps are reported for A2 eigenvectors; |<v2(B), u>| is unsquared, as in
    the pilot. Index 1 of A2 is its largest eigenvalue, index 2 the next.
    """
    n = h.n_nodes
    k2 = _homogeneous_k2(h)
    u = block_indicator(h.blocks2)
    a2 = triadic_adjacency(h.triangles, n).toarray()
    mu = float(u @ (a2 @ u))
    w, v = sla.eigh(a2)
    proj = (v.T @ u) ** 2
    best = int(np.argmax(proj[:-1]))
    lo, hi = bulk_edges(k2, r)
    b = normalized_layers(h, "mean")[1]
    wb, vb = lowest_eigs(b, 3, vectors=True)
    ov_b = abs(float(vb[:, 1] @ u))
    k_in = h.params["k2_in"].astype(float)
    out = {
        "mu": mu,
        "lam1_A2": float(w[-1]),
        "lam2_A2": float(w[-2]),
        "lam3_A2": float(w[-3]),
        "ov2_lam1": float(proj[-1]),
        "ov2_lam2": float(proj[-2]),
        "best_lam": float(w[best]),
        "best_ov2": float(proj[best]),
        "best_rank": int(n - 1 - best),
        "u_weight_above_edge": float(np.sum(proj[:-1][w[:-1] > hi])),
        "lam2_B": float(wb[1]),
        "lam3_B": float(wb[2]),
        "ov_B": ov_b,
        "id_err_lam2_B": float(abs(wb[1] - (2.0 - w[-2] / k2))),
        "id_err_ov_B": float(abs(ov_b - np.sqrt(proj[-2]))),
        "k2_in_mean": float(k_in.mean()),
        "k2_in_sizebiased": float((k_in**2).sum() / k_in.sum()) if k_in.sum() else 0.0,
        "realized_alpha_block": h.realized_alpha_block(),
    }
    hist = None
    if measure_bins is not None:
        hist = np.histogram(w[:-1], bins=measure_bins, weights=proj[:-1])[0]
    return out, hist
