"""Spectral observables of the multiorder Laplacian L(s) = (1 - s) A + s B.

Laplacians follow docs/notation.md (Lucas, Cencetti, Battiston 2020):
L1 = D1 - A1 and L2 = 2 K2 - A2, where A2[i, j] counts triangles holding i and j.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hosync.structures.sbm import HigherOrderSBM

DENSE_MAX_N = 1000
S_GRID = tuple(np.round(np.arange(0.1, 0.91, 0.1), 2).tolist())
NORMS = {"mean": 1.0, "diag": 0.5}
BUDGETS = ("sumB", "driveA")
VARIANTS = tuple(f"{b}_{n}" for b in BUDGETS for n in NORMS)
PRIMARY = "sumB_mean"


def pairwise_laplacian(
    edges: np.ndarray, n: int, weights: np.ndarray | None = None
) -> sp.csr_matrix:
    """Graph Laplacian D - A of an edge list, unit weights unless given."""
    i, j = edges[:, 0], edges[:, 1]
    w = np.ones(len(i)) if weights is None else np.asarray(weights, dtype=float)
    adj = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj).tocsr()


def triadic_laplacian(
    triangles: np.ndarray, n: int, weights: np.ndarray | None = None
) -> sp.csr_matrix:
    """Triadic Laplacian with diagonal 2 k2_i and off-diagonal minus shared-triangle counts.

    With weights, each triangle counts with its weight.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    rows = np.r_[a, b, a, c, b, c]
    cols = np.r_[b, a, c, a, c, b]
    adj = sp.coo_matrix((np.tile(w, 6), (rows, cols)), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj).tocsr()


def normalized_layers(h: HigherOrderSBM, norm: str = "mean") -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return (A, B) for one normalization.

    mean : A = L1 / K1_bar, B = L2 / K2_bar (Lucas et al.)
    node : A = D1^-1 L1, B = D2^-1 L2 (Zhang et al.); only for homogeneous degrees
    diag : A = L1 / K1_bar, B = L2 / (2 K2_bar), unit diagonal in both layers
    """
    n = h.n_nodes
    l1 = pairwise_laplacian(h.edges, n)
    l2 = triadic_laplacian(h.triangles, n)
    k1, k2 = h.k1(), h.k2()
    if norm == "mean":
        return l1 / k1.mean(), l2 / k2.mean()
    if norm == "diag":
        return l1 / k1.mean(), l2 / (2.0 * k2.mean())
    if norm == "node":
        if np.ptp(k1) or np.ptp(k2):
            raise NotImplementedError(
                "node normalization is non-symmetric for heterogeneous degrees"
            )
        return sp.diags(1.0 / k1) @ l1, sp.diags(1.0 / k2) @ l2
    raise ValueError(f"unknown norm {norm!r}")


def block_indicator(blocks: np.ndarray) -> np.ndarray:
    """Normalized +-1 indicator of a two-block partition."""
    u = np.where(blocks == blocks[0], 1.0, -1.0)
    return u / np.linalg.norm(u)


def lowest_eigs(
    m: sp.spmatrix, k: int = 3, vectors: bool = False, solver: str = "auto"
) -> tuple[np.ndarray, np.ndarray | None]:
    """Lowest k eigenpairs of a symmetric PSD Laplacian.

    solver = "dense" uses LAPACK eigh, "sparse" uses ARPACK eigsh in shift-invert
    mode around a small negative shift, "auto" picks dense for n <= DENSE_MAX_N.
    """
    n = m.shape[0]
    if solver == "auto":
        solver = "dense" if n <= DENSE_MAX_N else "sparse"
    if solver == "dense":
        dense = m.toarray() if sp.issparse(m) else np.asarray(m)
        if vectors:
            w, v = sla.eigh(dense, subset_by_index=[0, k - 1])
            return w, v
        w = sla.eigh(dense, subset_by_index=[0, k - 1], eigvals_only=True)
        return w, None
    if solver == "sparse":
        shift = -1e-2 * float(m.diagonal().mean())
        mc = sp.csc_matrix(m)
        lu = spla.splu(mc - shift * sp.identity(n, format="csc"), permc_spec="MMD_AT_PLUS_A")
        op_inv = spla.LinearOperator(mc.shape, matvec=lu.solve, dtype=float)
        v0 = np.random.default_rng(0).standard_normal(n)
        w, v = spla.eigsh(
            mc, k=k, sigma=shift, which="LM", OPinv=op_inv, v0=v0, tol=1e-12, maxiter=10 * n
        )
        order = np.argsort(w)
        return w[order], (v[:, order] if vectors else None)
    raise ValueError(f"unknown solver {solver!r}")


def warn_if_disconnected(lam_a: float, lam_b: float, tol: float = 1e-9) -> bool:
    """Warn when a layer gap vanishes; R and zeta are then not the quantities of the paper.

    A disconnected layer has lambda2 = 0, the second-smallest eigenvalue is no longer
    its relaxation rate, and the references of R and zeta degenerate. Returns True
    when the warning was issued.
    """
    if min(lam_a, lam_b) > tol:
        return False
    warnings.warn(
        f"layer gap below {tol:g} (lambda2(A) = {lam_a:.3g}, lambda2(B) = {lam_b:.3g}): "
        "a layer is disconnected and R, zeta are not meaningful",
        RuntimeWarning,
        stacklevel=2,
    )
    return True


def residual(lam_mix: float, lam_a: float, lam_b: float, s: float) -> float:
    """R(s) = [lambda2(L(s)) - additive] / additive, additive = (1-s) lam_a + s lam_b."""
    additive = (1.0 - s) * lam_a + s * lam_b
    return (lam_mix - additive) / additive


def superdiffusion_index(lam_mix: float, lam_a: float, lam_b: float) -> float:
    """zeta = lambda2(L(s)) / max(lambda2(A), lambda2(B)) - 1 (Cencetti and Battiston)."""
    return lam_mix / max(lam_a, lam_b) - 1.0


def convex_weight(s: float, budget: str, norm: str, k1_bar: float, k2_bar: float) -> float:
    """Convex weight p of the triadic layer for budget and norm at allocation s.

    sumB  : sigma = 1 - s, sigma_delta = s, so p = s.
    driveA: sigma K1_bar = 1 - s, sigma_delta K2_bar = s, so
            p = (s / K2_bar) / ((1 - s) / K1_bar + s / K2_bar).
    The Laplacian is sigma X + sigma_delta Y with X, Y the normalized layers;
    R and zeta are evaluated on the convex combination (1 - p) X + p Y.
    """
    if budget == "sumB":
        return s
    if budget == "driveA":
        w1, w2 = (1.0 - s) / k1_bar, s / k2_bar
        return w2 / (w1 + w2)
    raise ValueError(f"unknown budget {budget!r}")


def mix_parameter(p: float, norm: str) -> float:
    """Map a convex weight on (A, g B) to the convex weight on (A, B)."""
    g = NORMS[norm]
    return p * g / ((1.0 - p) + p * g)


def endpoint_slope(lam_a: float, lam_b: float, rq_b_on_a: float, rq_a_on_b: float) -> float:
    """Relative slope of lambda2 at the faster layer's end of the mixture, pointing inward.

    For the convex mixture (1 - p) X + p Y, lambda2 is concave in p, so its supremum
    over 0 < p < 1 exceeds max(lambda2(X), lambda2(Y)) exactly when it rises on leaving
    the endpoint of the layer with the larger lambda2. With a simple lambda2 there the
    slope is the Rayleigh quotient of the other layer on that layer's Fiedler vector
    minus its lambda2. Arguments: lam_a = lambda2(X), lam_b = lambda2(Y),
    rq_b_on_a = v_X' Y v_X, rq_a_on_b = v_Y' X v_Y. Returns the slope divided by the
    larger lambda2; sup_p zeta > 0 iff the value is positive.
    """
    if lam_b >= lam_a:
        return (rq_a_on_b - lam_b) / lam_b
    return (rq_b_on_a - lam_a) / lam_a


def instance_observables(
    h: HigherOrderSBM, s_grid=S_GRID, solver: str = "auto", variants=VARIANTS, endpoint=False
) -> dict:
    """All per-instance spectral observables as a flat dict.

    With endpoint=True the dict also holds zeta_endpoint_<norm> for every
    normalization (see endpoint_slope), the grid-free test of sup_s zeta > 0.
    """
    a, b = normalized_layers(h, "mean")
    wa, va = lowest_eigs(a, 3, vectors=True, solver=solver)
    wb, vb = lowest_eigs(b, 3, vectors=True, solver=solver)
    u1 = block_indicator(h.blocks1)
    u2 = block_indicator(h.blocks2)
    k1_bar, k2_bar = float(h.k1().mean()), float(h.k2().mean())

    out = {
        "lam2_A": wa[1],
        "lam3_A": wa[2],
        "lam2_B": wb[1],
        "lam3_B": wb[2],
        "ov_A_u1": abs(float(va[:, 1] @ u1)),
        "ov_B_u2": abs(float(vb[:, 1] @ u2)),
        "ov_A_B": abs(float(va[:, 1] @ vb[:, 1])),
        "rq_B_u2": float(u2 @ (b @ u2)),
        "rq_A_u1": float(u1 @ (a @ u1)),
        "realized_alpha_block": h.realized_alpha_block(),
        "frac_tri_within_block": h.fraction_triangles_within_block(),
    }
    warn_if_disconnected(wa[1], wb[1])
    if endpoint:
        rq_b_on_a = float(va[:, 1] @ (b @ va[:, 1]))
        rq_a_on_b = float(vb[:, 1] @ (a @ vb[:, 1]))
        for norm, g in NORMS.items():
            out[f"zeta_endpoint_{norm}"] = endpoint_slope(
                wa[1], g * wb[1], g * rq_b_on_a, rq_a_on_b
            )

    cache: dict[float, float] = {}

    def lam2_mix(t: float) -> float:
        key = round(t, 12)
        if key not in cache:
            w, _ = lowest_eigs((1.0 - t) * a + t * b, 2, solver=solver)
            cache[key] = float(w[1])
        return cache[key]

    s_arr = np.asarray(s_grid, dtype=float)
    half = int(np.argmin(np.abs(s_arr - 0.5)))
    for var in variants:
        budget, norm = var.split("_")
        g = NORMS[norm]
        lam_x, lam_y = wa[1], g * wb[1]
        r_vals, z_vals = [], []
        for s in s_arr:
            p = convex_weight(float(s), budget, norm, k1_bar, k2_bar)
            t = mix_parameter(p, norm)
            lam_conv = ((1.0 - p) + p * g) * lam2_mix(t)
            r_vals.append(residual(lam_conv, lam_x, lam_y, p))
            z_vals.append(superdiffusion_index(lam_conv, lam_x, lam_y))
        r_vals, z_vals = np.array(r_vals), np.array(z_vals)
        out[f"R_max_{var}"] = float(r_vals.max())
        out[f"R_argmax_s_{var}"] = float(s_arr[int(r_vals.argmax())])
        out[f"R_s05_{var}"] = float(r_vals[half])
        out[f"zeta_max_{var}"] = float(z_vals.max())
        out[f"zeta_argmax_s_{var}"] = float(s_arr[int(z_vals.argmax())])
        out[f"zeta_s05_{var}"] = float(z_vals[half])
        if var == PRIMARY:
            out["R_min_" + var] = float(r_vals.min())
            for s, r, z in zip(s_arr, r_vals, z_vals, strict=True):
                out[f"lam2L_s{s:.2f}"] = lam2_mix(float(s))
                out[f"R_s{s:.2f}"] = float(r)
                out[f"zeta_s{s:.2f}"] = float(z)
    return out


def two_mode_residual(
    lam_a: float, mu_a: float, lam_b: float, mu_b: float, sin2: float, s: float
) -> float:
    """Residual of a two-mode model of L(s) = (1 - s) A + s B.

    A acts as lam_a on its slow mode a and mu_a on the orthogonal direction in
    span(a, b); B acts as lam_b on b and mu_b orthogonally; sin2 is the squared
    sine of the angle between a and b. Returns R(s) of the 2 x 2 restriction.
    """
    c = np.sqrt(max(0.0, 1.0 - sin2))
    sn = np.sqrt(max(0.0, sin2))
    b = np.array([c, sn])
    a2 = np.diag([lam_a, mu_a])
    b2 = mu_b * np.eye(2) + (lam_b - mu_b) * np.outer(b, b)
    lam = float(np.linalg.eigvalsh((1.0 - s) * a2 + s * b2)[0])
    return residual(lam, lam_a, lam_b, s)


def centered_indicator_basis(labels: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (N x r) of the span of the class indicators centered to mean zero."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    ind = (labels[:, None] == classes[None, :]).astype(float)
    ind -= ind.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(ind, full_matrices=False)
    return u[:, sv > tol * max(1.0, sv.max())]


def span_fraction(v: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of the squared norm of v lying in the span of an orthonormal basis."""
    return float(np.sum((basis.T @ v) ** 2) / np.dot(v, v))


def ritz_lowest(a: sp.spmatrix, b: sp.spmatrix, basis: np.ndarray, s_grid) -> np.ndarray:
    """Lowest Ritz value of (1 - s) A + s B on span(basis) for each s.

    Every value is an upper bound on lambda2 when the basis is orthogonal to
    the constant vector.
    """
    qa = basis.T @ (a @ basis)
    qb = basis.T @ (b @ basis)
    return np.array([np.linalg.eigvalsh((1.0 - s) * qa + s * qb)[0] for s in s_grid])


def mixture_curves(
    a: sp.spmatrix,
    b: sp.spmatrix,
    k1_bar: float,
    k2_bar: float,
    s_grid=S_GRID,
    variants=VARIANTS,
    solver: str = "auto",
) -> dict:
    """R(s) and zeta(s) for every budget/normalization variant from mean-normalized A, B.

    Returns {variant: (R array, zeta array)} plus "lam2_mix" for the mixing
    parameter of the primary variant. Same conventions as instance_observables.
    """
    wa = lowest_eigs(a, 2, solver=solver)[0][1]
    wb = lowest_eigs(b, 2, solver=solver)[0][1]
    cache: dict[float, float] = {}

    def lam2_mix(t: float) -> float:
        key = round(t, 12)
        if key not in cache:
            cache[key] = float(lowest_eigs((1.0 - t) * a + t * b, 2, solver=solver)[0][1])
        return cache[key]

    out = {}
    for var in variants:
        budget, norm = var.split("_")
        g = NORMS[norm]
        lam_x, lam_y = wa, g * wb
        r_vals, z_vals = [], []
        for s in s_grid:
            p = convex_weight(float(s), budget, norm, k1_bar, k2_bar)
            t = mix_parameter(p, norm)
            lam_conv = ((1.0 - p) + p * g) * lam2_mix(t)
            r_vals.append(residual(lam_conv, lam_x, lam_y, p))
            z_vals.append(superdiffusion_index(lam_conv, lam_x, lam_y))
        out[var] = (np.array(r_vals), np.array(z_vals))
    out["lam2_mix"] = np.array([lam2_mix(float(s)) for s in s_grid])
    return out


def ritz_curves(
    a: sp.spmatrix,
    b: sp.spmatrix,
    basis: np.ndarray,
    k1_bar: float,
    k2_bar: float,
    s_grid=S_GRID,
    variants=VARIANTS,
) -> dict:
    """Ritz-bound versions of R(s) and zeta(s) for every variant (as mixture_curves).

    lambda2 of each mixture is replaced by the lowest Ritz value on span(basis),
    an upper bound when the basis is orthogonal to the constant vector, while the
    layers keep their exact lambda2. So the returned R and zeta are upper bounds
    on the exact ones, with equality when the basis contains the mixture's
    Fiedler vector. Returns {variant: (R array, zeta array)} plus "ritz_mix".
    """
    wa = lowest_eigs(a, 2)[0][1]
    wb = lowest_eigs(b, 2)[0][1]
    centered = basis - basis.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(centered, full_matrices=False)
    q = u[:, sv > 1e-10 * max(1.0, float(sv.max()))]
    qa, qb = q.T @ (a @ q), q.T @ (b @ q)

    def ritz(t: float) -> float:
        return float(np.linalg.eigvalsh((1.0 - t) * qa + t * qb)[0])

    out = {}
    for var in variants:
        budget, norm = var.split("_")
        g = NORMS[norm]
        lam_x, lam_y = wa, g * wb
        r_vals, z_vals = [], []
        for s in s_grid:
            p = convex_weight(float(s), budget, norm, k1_bar, k2_bar)
            lam_conv = ((1.0 - p) + p * g) * ritz(mix_parameter(p, norm))
            r_vals.append(residual(lam_conv, lam_x, lam_y, p))
            z_vals.append(superdiffusion_index(lam_conv, lam_x, lam_y))
        out[var] = (np.array(r_vals), np.array(z_vals))
    out["ritz_mix"] = np.array([ritz(float(s)) for s in s_grid])
    return out


def sym_normalized(lap: sp.spmatrix) -> sp.csr_matrix:
    """D^-1/2 L D^-1/2 with D the diagonal of L (every node needs positive degree)."""
    d = np.asarray(lap.diagonal(), dtype=float)
    if np.any(d <= 0):
        raise ValueError("sym normalization needs positive degree on every node")
    dinv = sp.diags(1.0 / np.sqrt(d))
    return (dinv @ lap @ dinv).tocsr()


def sym_observables(l1: sp.spmatrix, l2: sp.spmatrix, s_grid=S_GRID, solver: str = "auto") -> dict:
    """R and zeta of L_sym(s) = (1 - s) D1^-1/2 L1 D1^-1/2 + s D2^-1/2 L2 D2^-1/2.

    Variant "sumB_sym": the per-node version of norm diag (unit diagonal in each
    layer); for homogeneous degrees it equals sumB_diag exactly.

    Ground states differ: the kernel of D_i^-1/2 L_i D_i^-1/2 is D_i^1/2 1, so
    unless D1 is proportional to D2 the two layers share no zero mode,
    lambda1(L_sym(s)) > 0 for 0 < s < 1, and R >= 0 is NOT guaranteed by
    Courant-Fischer (it is exact only for D1 proportional to D2). With c the
    cosine between the two normalized ground states,
    lambda1(L_sym(s)) <= 2 (1 - c^2) min(s, 1 - s), because each normalized
    Laplacian has spectrum in [0, 2]. R and zeta use lambda2(L_sym(s)) against
    the layers' lambda2; ground_cos_sym, lam1_max_sumB_sym,
    lam1_over_lam2_max_sumB_sym and R_min_sumB_sym record how far an instance
    is from the exact case. Also returns the localization of the random-walk
    Fiedler vectors D^-1/2 x of each layer and the sin^2 between them.
    """
    a, b = sym_normalized(l1), sym_normalized(l2)
    wa, xa = lowest_eigs(a, 2, vectors=True, solver=solver)
    wb, xb = lowest_eigs(b, 2, vectors=True, solver=solver)
    d1 = np.asarray(l1.diagonal(), dtype=float)
    d2 = np.asarray(l2.diagonal(), dtype=float)
    ya = xa[:, 1] / np.sqrt(d1)
    yb = xb[:, 1] / np.sqrt(d2)
    ya, yb = ya / np.linalg.norm(ya), yb / np.linalg.norm(yb)
    s_arr = np.asarray(s_grid, dtype=float)
    low = np.array([lowest_eigs((1.0 - s) * a + s * b, 2, solver=solver)[0][:2] for s in s_arr])
    lam1, lam = low[:, 0], low[:, 1]
    r = np.array([residual(x, wa[1], wb[1], s) for x, s in zip(lam, s_arr, strict=True)])
    g1, g2 = np.sqrt(d1) / np.linalg.norm(np.sqrt(d1)), np.sqrt(d2) / np.linalg.norm(np.sqrt(d2))
    cos0 = float(g1 @ g2)
    inner = (s_arr > 0) & (s_arr < 1)
    z = np.array([superdiffusion_index(x, wa[1], wb[1]) for x in lam])
    half = int(np.argmin(np.abs(s_arr - 0.5)))
    return {
        "lam2_A_sym": float(wa[1]),
        "lam2_B_sym": float(wb[1]),
        "R_max_sumB_sym": float(r.max()),
        "R_argmax_s_sumB_sym": float(s_arr[int(r.argmax())]),
        "R_s05_sumB_sym": float(r[half]),
        "zeta_max_sumB_sym": float(z.max()),
        "zeta_argmax_s_sumB_sym": float(s_arr[int(z.argmax())]),
        "zeta_s05_sumB_sym": float(z[half]),
        "R_min_sumB_sym": float(r.min()),
        "ground_cos_sym": cos0,
        "lam1_max_sumB_sym": float(lam1.max()),
        "lam1_bound_max_sumB_sym": float(2.0 * (1.0 - cos0**2) * 0.5),
        "lam1_over_lam2_max_sumB_sym": float(np.max(lam1[inner] / lam[inner]))
        if inner.any()
        else float("nan"),
        "lam1_s05_sumB_sym": float(lam1[half]),
        "rw_sin2_A_B": float(1.0 - (ya @ yb) ** 2),
        "rw_pn_v2_A": float(1.0 / np.sum(ya**4)),
        "rw_pn_v2_B": float(1.0 / np.sum(yb**4)),
        "rw_deg_mass_v2_A": float(ya**2 @ d1 / d1.mean()),
        "rw_deg_mass_v2_B": float(yb**2 @ d2 / d2.mean()),
        "_rw_v2_A": ya,
        "_rw_v2_B": yb,
    }
