"""Grid-free maxima over the mixing weight and the random-walk normalized mixture.

Two pieces.

1. Exact suprema over s. For every convention the Laplacian is a positive
   multiple of L(t) = (1 - t) A + t B at a convention-dependent weight t(s)
   that maps (0, 1) onto itself (Appendix A of the paper). Hence

       sup_s R_conv(s)    = sup_t R(t),
       sup_s zeta_conv(s) = sup_t zeta_g(t),
       zeta_g(t) = lambda2(L(t)) / ([(1 - t) + t / g] max(lambda2(A), g lambda2(B))) - 1,

   with g = 1 (mean) or 1/2 (diag); the budget drops out. lambda2(L(t)) is
   concave in t (a minimum of linear functions), so R(t) and zeta_g(t), each a
   concave function over a positive affine one, are quasi-concave and
   unimodal on [0, 1]. A bounded Brent search therefore finds the supremum,
   and the endpoint test decides the sign of sup zeta exactly.

2. The random-walk normalized mixture,

       N(s) = D(s)^-1/2 [(1 - s) A + s B] D(s)^-1/2,   D(s) = (1 - s) diag(A) + s diag(B),

   which has the exact zero mode D(s)^1/2 1 for every s and every degree
   sequence. It is the symmetric form of the random walk on the combined
   weighted graph; lambda2(N(s)) is the relaxation rate of
   dx/dt = -D(s)^-1 L(s) x, which conserves 1' D(s) x. For homogeneous
   degrees N(s) = (1 - q) A + q B / 2 with q = 2 s / (1 + s), the diag
   normalization at a reparametrized weight. Its additive reference weights
   the layer gaps by the layer masses m_A = tr diag(A), m_B = tr diag(B),

       l_N(s) = [(1 - s) m_A lambda2(N_A) + s m_B lambda2(N_B)] / [(1 - s) m_A + s m_B],

   which reduces to the diag reference at weight q. R_N >= 0 is guaranteed
   when diag(A) is proportional to diag(B), not in general, so min_s R_N is
   recorded.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize_scalar

from hosync.observables.spectral import NORMS, endpoint_slope, lowest_eigs

T_TOL = 1e-6
N_GRID_N = 41
SOLVER = "lanczos"
LANCZOS_CAP = 300
FALLBACKS = [0]


def _row_bound(m: sp.spmatrix) -> float:
    """Gershgorin bound on the largest eigenvalue of a symmetric matrix."""
    return float(np.max(np.asarray(abs(m).sum(axis=1)).ravel()))


def lam2_deflated(
    m: sp.spmatrix, z: np.ndarray | None = None, v0: np.ndarray | None = None, k: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest k eigenpairs of a PSD matrix on the complement of its known zero mode z.

    Lanczos on c I - M restricted to z-perp, with c a Gershgorin bound, so no
    factorization is needed. z defaults to the normalized constant vector.
    Returns (eigenvalues ascending, eigenvectors as columns).
    """
    n = m.shape[0]
    z = np.full(n, 1.0 / np.sqrt(n)) if z is None else z / np.linalg.norm(z)
    if SOLVER == "shift_invert":
        return _lowest_shift_invert(m, z, v0, k)
    c = _row_bound(m) * 1.01 + 1e-12

    def matvec(x: np.ndarray) -> np.ndarray:
        x = np.ravel(x)
        x = x - z * (z @ x)
        y = c * x - m @ x
        return y - z * (z @ y)

    op = spla.LinearOperator((n, n), matvec=matvec, dtype=float)
    if v0 is None:
        v0 = np.random.default_rng(0).standard_normal(n)
    v0 = v0 - z * (z @ v0)
    if SOLVER == "lanczos":
        w, v = spla.eigsh(op, k=k, which="LA", v0=v0, tol=1e-12, maxiter=50 * n)
    else:
        try:
            w, v = spla.eigsh(op, k=k, which="LA", v0=v0, tol=1e-12, maxiter=LANCZOS_CAP)
        except spla.ArpackNoConvergence:
            FALLBACKS[0] += 1
            return _lowest_shift_invert(m, z, v0, k)
    lam = c - w
    order = np.argsort(lam)
    return lam[order], v[:, order]


def _lowest_shift_invert(
    m: sp.spmatrix, z: np.ndarray, v0: np.ndarray | None, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest k eigenpairs on z-perp by shift-invert Lanczos about a small negative shift.

    Robust when lambda2 is nearly degenerate, where Lanczos on c I - M is slow.
    The zero mode is among the k + 1 eigenpairs nearest the shift and is dropped.
    """
    n = m.shape[0]
    shift = 1e-3 * float(np.mean(m.diagonal()))
    if v0 is None:
        v0 = np.random.default_rng(0).standard_normal(n)
    w, v = spla.eigsh(sp.csc_matrix(m), k=k + 1, sigma=-shift, which="LM", v0=v0, tol=1e-12)
    drop = int(np.argmax(np.abs(z @ v)))
    keep = [i for i in range(k + 1) if i != drop]
    w, v = w[keep], v[:, keep]
    v = v - np.outer(z, z @ v)
    v = v / np.linalg.norm(v, axis=0)
    order = np.argsort(w)
    return w[order], v[:, order]


class Mixture:
    """lambda2 of L(t) = (1 - t) A + t B with warm starts and a cache."""

    def __init__(self, a: sp.spmatrix, b: sp.spmatrix):
        self.a = sp.csr_matrix(a)
        self.b = sp.csr_matrix(b)
        self.cache: dict[float, float] = {}
        self.v = None
        self.evals = 0

    def __call__(self, t: float) -> float:
        key = round(float(t), 12)
        if key not in self.cache:
            m = (1.0 - t) * self.a + t * self.b
            w, v = lam2_deflated(m, v0=self.v)
            self.v = v[:, 0]
            self.cache[key] = float(w[0])
            self.evals += 1
        return self.cache[key]


def _layer_eigs(m: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Lowest three eigenpairs (zero mode first) in the layout of lowest_eigs."""
    n = m.shape[0]
    if n <= 1000:
        return lowest_eigs(m, 3, vectors=True)
    w, v = lam2_deflated(m, k=2)
    z = np.full((n, 1), 1.0 / np.sqrt(n))
    return np.r_[0.0, w], np.hstack([z, v])


def _sup_unimodal(fun, lo: float = 0.0, hi: float = 1.0) -> tuple[float, float]:
    """Maximum of a unimodal function on [lo, hi]: (argmax, max), endpoints included."""
    res = minimize_scalar(
        lambda t: -fun(t), bounds=(lo, hi), method="bounded", options={"xatol": T_TOL}
    )
    cands = [(float(res.x), -float(res.fun)), (lo, fun(lo)), (hi, fun(hi))]
    return max(cands, key=lambda c: c[1])


def exact_sup_observables(a: sp.spmatrix, b: sp.spmatrix, prefix: str = "") -> dict:
    """Grid-free sup over the weight of R and zeta_g for g in NORMS, plus the endpoint test.

    a, b are the mean-normalized layers. Keys: lam2_A, lam2_B, R_sup, R_sup_t,
    zeta_sup_<norm>, zeta_sup_t_<norm>, zeta_endpoint_<norm>, lam2_evals.
    R_sup is the same in all four conventions; zeta_sup_<norm> in both budgets.
    """
    wa, va = _layer_eigs(a)
    wb, vb = _layer_eigs(b)
    lam_a, lam_b = float(wa[1]), float(wb[1])
    mix = Mixture(a, b)
    mix.cache[0.0], mix.cache[1.0] = lam_a, lam_b
    mix.v = va[:, 1]

    def r_of(t: float) -> float:
        add = (1.0 - t) * lam_a + t * lam_b
        return mix(t) / add - 1.0

    out = {f"{prefix}lam2_A": lam_a, f"{prefix}lam2_B": lam_b}
    out[f"{prefix}lam3_A"], out[f"{prefix}lam3_B"] = float(wa[2]), float(wb[2])
    t_r, r_sup = _sup_unimodal(r_of)
    out[f"{prefix}R_sup"], out[f"{prefix}R_sup_t"] = r_sup, t_r
    rq_b_on_a = float(va[:, 1] @ (b @ va[:, 1]))
    rq_a_on_b = float(vb[:, 1] @ (a @ vb[:, 1]))
    for norm, g in NORMS.items():
        top = max(lam_a, g * lam_b)

        def z_of(t: float, g=g, top=top) -> float:
            return mix(t) / (((1.0 - t) + t / g) * top) - 1.0

        t_z, z_sup = _sup_unimodal(z_of)
        out[f"{prefix}zeta_sup_{norm}"] = z_sup
        out[f"{prefix}zeta_sup_t_{norm}"] = t_z
        out[f"{prefix}zeta_endpoint_{norm}"] = endpoint_slope(
            lam_a, g * lam_b, g * rq_b_on_a, rq_a_on_b
        )
    out[f"{prefix}lam2_evals"] = mix.evals
    out[f"{prefix}_va"] = va[:, 1]
    out[f"{prefix}_vb"] = vb[:, 1]
    return out


def ritz_sup_residual(
    a: sp.spmatrix, b: sp.spmatrix, basis: np.ndarray, lam_a: float, lam_b: float
) -> float:
    """sup_t of the Ritz-bound residual on span(basis) (centered, orthonormalized here)."""
    centered = basis - basis.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(centered, full_matrices=False)
    q = u[:, sv > 1e-10 * max(1.0, float(sv.max()))]
    qa, qb = q.T @ (a @ q), q.T @ (b @ q)

    def r_of(t: float) -> float:
        lam = float(np.linalg.eigvalsh((1.0 - t) * qa + t * qb)[0])
        return lam / ((1.0 - t) * lam_a + t * lam_b) - 1.0

    return _sup_unimodal(r_of)[1]


def rw_normalized(
    a: sp.spmatrix, b: sp.spmatrix, s: float
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """N(s) = D(s)^-1/2 [(1 - s) A + s B] D(s)^-1/2, its zero mode, and D(s)."""
    lap = sp.csr_matrix((1.0 - s) * a + s * b)
    d = np.asarray(lap.diagonal(), dtype=float)
    if np.any(d <= 0):
        raise ValueError("every node needs positive degree in the mixture")
    dinv = sp.diags(1.0 / np.sqrt(d))
    return (dinv @ lap @ dinv).tocsr(), np.sqrt(d), d


def rw_observables(a: sp.spmatrix, b: sp.spmatrix, n_grid: int = N_GRID_N) -> dict:
    """R_N and zeta_N of the random-walk normalized mixture N(s), sup over s.

    lambda2(N(s)) need not be concave in s, so the supremum is taken on a grid
    of n_grid points in [0, 1] and refined by a bounded search around the best
    grid point; the number of local maxima on the grid is recorded. Also returns
    min_s R_N, the zero-mode residual |N(s) z(s)| (should be ~1e-15), and the
    localization of the random-walk Fiedler vectors D^-1/2 x of each layer.
    """
    na, za, da = rw_normalized(a, b, 0.0)
    nb, zb, db = rw_normalized(a, b, 1.0)
    wa, xa = lam2_deflated(na, z=za, k=1)
    wb, xb = lam2_deflated(nb, z=zb, k=1)
    lam_a, lam_b = float(wa[0]), float(wb[0])
    m_a, m_b = float(da.sum()), float(db.sum())
    cache: dict[float, float] = {0.0: lam_a, 1.0: lam_b}
    state = {"v": xa[:, 0], "zero": 0.0}

    def lam2(s: float) -> float:
        key = round(float(s), 12)
        if key not in cache:
            m, z, _ = rw_normalized(a, b, s)
            state["zero"] = max(state["zero"], float(np.linalg.norm(m @ (z / np.linalg.norm(z)))))
            w, v = lam2_deflated(m, z=z, v0=state["v"])
            state["v"] = v[:, 0]
            cache[key] = float(w[0])
        return cache[key]

    def ell(s: float) -> float:
        return ((1.0 - s) * m_a * lam_a + s * m_b * lam_b) / ((1.0 - s) * m_a + s * m_b)

    def r_of(s: float) -> float:
        return lam2(s) / ell(s) - 1.0

    top = max(lam_a, lam_b)

    def z_of(s: float) -> float:
        return lam2(s) / top - 1.0

    grid = np.linspace(0.0, 1.0, n_grid)
    rg = np.array([r_of(s) for s in grid])
    zg = np.array([z_of(s) for s in grid])
    out = {"N_lam2_A": lam_a, "N_lam2_B": lam_b, "N_R_min": float(rg.min())}
    for name, vals, fun in (("R", rg, r_of), ("zeta", zg, z_of)):
        i = int(np.argmax(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
        t_best, v_best = _sup_unimodal(fun, lo, hi)
        if vals[i] > v_best:
            t_best, v_best = float(grid[i]), float(vals[i])
        inner = vals[1:-1]
        peaks = int(np.sum((inner > vals[:-2]) & (inner > vals[2:])))
        out[f"N_{name}_sup"], out[f"N_{name}_sup_s"] = v_best, t_best
        out[f"N_{name}_grid_peaks"] = peaks
    out["N_zero_mode_residual"] = state["zero"]
    ya = xa[:, 0] / np.sqrt(da)
    yb = xb[:, 0] / np.sqrt(db)
    ya, yb = ya / np.linalg.norm(ya), yb / np.linalg.norm(yb)
    out["N_sin2_A_B"] = float(1.0 - (ya @ yb) ** 2)
    out["N_pn_v2_A"] = float(1.0 / np.sum(ya**4))
    out["N_pn_v2_B"] = float(1.0 / np.sum(yb**4))
    out["N_deg_mass_v2_A"] = float(ya**2 @ da / da.mean())
    out["N_deg_mass_v2_B"] = float(yb**2 @ db / db.mean())
    out["_N_v2_A"], out["_N_v2_B"] = ya, yb
    return out
