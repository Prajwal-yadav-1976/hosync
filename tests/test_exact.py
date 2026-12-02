import numpy as np
import scipy.linalg as sla

from hosync.observables import NORMS, lowest_eigs, normalized_layers
from hosync.observables.exact import (
    exact_sup_observables,
    lam2_deflated,
    ritz_sup_residual,
    rw_normalized,
    rw_observables,
)
from hosync.structures import higher_order_sbm, swap_partition, two_block_partition
from hosync.structures.heterogeneous import heterogeneous_degrees


def _instance(n=400, k2=6, alpha=0.5, p=0.0, seed=3):
    rng = np.random.default_rng(seed)
    b1 = two_block_partition(n)
    b2 = b1 if p == 0 else swap_partition(b1, p, rng)[0]
    return higher_order_sbm(b1, 10, 9, k2, alpha, blocks2=b2, seed=np.random.SeedSequence(seed))


def _hetero(n=400, spec="nb1.0", coupling="indep", seed=5):
    rng = np.random.default_rng(seed)
    b1 = two_block_partition(n)
    k1, k1_in, k2 = heterogeneous_degrees(b1, 10, 12, spec, coupling, 0.9, rng)
    return higher_order_sbm(b1, k1, k1_in, k2, 0.5, seed=np.random.SeedSequence(seed))


def _dense_lam2(m):
    return float(sla.eigh(m.toarray(), eigvals_only=True, subset_by_index=[0, 1])[1])


def test_lam2_deflated_matches_dense():
    for h in (_instance(), _instance(p=0.3), _hetero()):
        a, b = normalized_layers(h, "mean")
        for t in (0.0, 0.3, 0.7, 1.0):
            m = (1 - t) * a + t * b
            assert abs(lam2_deflated(m)[0][0] - _dense_lam2(m)) < 1e-9


def test_exact_sup_matches_fine_scan():
    h = _instance(p=0.2, alpha=0.8)
    a, b = normalized_layers(h, "mean")
    obs = exact_sup_observables(a, b)
    ts = np.linspace(0, 1, 2001)
    lam = np.array([_dense_lam2((1 - t) * a + t * b) for t in ts])
    la, lb = obs["lam2_A"], obs["lam2_B"]
    r = lam / ((1 - ts) * la + ts * lb) - 1
    assert obs["R_sup"] >= r.max() - 1e-9
    assert obs["R_sup"] - r.max() < 1e-6
    for norm, g in NORMS.items():
        z = lam / (((1 - ts) + ts / g) * max(la, g * lb)) - 1
        assert obs[f"zeta_sup_{norm}"] >= z.max() - 1e-9
        assert obs[f"zeta_sup_{norm}"] - z.max() < 1e-6


def test_endpoint_sign_agrees_with_sup():
    for alpha, p in ((0.2, 0.0), (0.9, 0.0), (0.9, 0.3)):
        a, b = normalized_layers(_instance(alpha=alpha, p=p), "mean")
        obs = exact_sup_observables(a, b)
        for norm in NORMS:
            e, z = obs[f"zeta_endpoint_{norm}"], obs[f"zeta_sup_{norm}"]
            if abs(e) > 1e-3:
                assert (e > 0) == (z > 1e-9)


def test_rw_operator_zero_mode_and_homogeneous_reduction():
    h = _instance(p=0.2, alpha=0.8)
    a, b = normalized_layers(h, "mean")
    for s in (0.2, 0.6):
        m, z, _ = rw_normalized(a, b, s)
        assert np.linalg.norm(m @ z) < 1e-12 * np.linalg.norm(z)
    rw = rw_observables(a, b)
    ex = exact_sup_observables(a, b)
    assert abs(rw["N_zeta_sup"] - ex["zeta_sup_diag"]) < 1e-6
    assert abs(rw["N_R_sup"] - ex["R_sup"]) < 1e-6
    assert rw["N_R_min"] > -1e-9


def test_rw_operator_heterogeneous_zero_mode():
    a, b = normalized_layers(_hetero(), "mean")
    rw = rw_observables(a, b)
    assert rw["N_zero_mode_residual"] < 1e-10
    m, z, _ = rw_normalized(a, b, 0.5)
    w = sla.eigh(m.toarray(), eigvals_only=True, subset_by_index=[0, 1])
    assert abs(w[0]) < 1e-10


def test_ritz_sup_is_an_upper_bound():
    h = _instance(p=0.25, alpha=0.9)
    a, b = normalized_layers(h, "mean")
    la, lb = lowest_eigs(a, 2)[0][1], lowest_eigs(b, 2)[0][1]
    basis = (2 * h.blocks1 + h.blocks2)[:, None] == np.arange(4)[None, :]
    bound = ritz_sup_residual(a, b, basis.astype(float), la, lb)
    assert bound >= exact_sup_observables(a, b)["R_sup"] - 1e-9
