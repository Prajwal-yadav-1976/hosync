import warnings

import numpy as np
import pytest

from hosync.observables import (
    NORMS,
    PRIMARY,
    S_GRID,
    VARIANTS,
    endpoint_slope,
    instance_observables,
    lowest_eigs,
    normalized_layers,
    pairwise_laplacian,
    residual,
    triadic_laplacian,
    warn_if_disconnected,
)
from hosync.structures import higher_order_sbm, two_block_partition


@pytest.fixture(scope="module")
def h():
    return higher_order_sbm(two_block_partition(204), 10, 9, 6, 0.4, seed=21)


def test_laplacian_rows_sum_zero_and_psd(h):
    for lap in (pairwise_laplacian(h.edges, h.n_nodes), triadic_laplacian(h.triangles, h.n_nodes)):
        np.testing.assert_allclose(np.asarray(lap.sum(axis=1)).ravel(), 0.0, atol=1e-12)
        assert np.allclose(lap.toarray(), lap.toarray().T)
        assert np.linalg.eigvalsh(lap.toarray()).min() > -1e-10


def test_triadic_laplacian_convention(h):
    l2 = triadic_laplacian(h.triangles, h.n_nodes).toarray()
    np.testing.assert_array_equal(np.diag(l2), 2 * h.k2())
    a, b, c = h.triangles[0]
    shared = sum(1 for t in h.triangles if a in t and b in t)
    assert l2[a, b] == -shared


def test_node_equals_mean_for_homogeneous_degrees(h):
    am, bm = normalized_layers(h, "mean")
    an, bn = normalized_layers(h, "node")
    np.testing.assert_allclose(am.toarray(), an.toarray())
    np.testing.assert_allclose(bm.toarray(), bn.toarray())


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.45, 0.7, 0.98])
@pytest.mark.parametrize("seed", [1, 2])
def test_residual_nonnegative(alpha, seed):
    g = higher_order_sbm(two_block_partition(204), 10, 9, 9, alpha, seed=seed)
    a, b = normalized_layers(g, "mean")
    wa = lowest_eigs(a, 2)[0][1]
    wb = lowest_eigs(b, 2)[0][1]
    for s in np.linspace(0.0, 1.0, 21):
        lam = lowest_eigs((1 - s) * a + s * b, 2)[0][1]
        assert residual(lam, wa, wb, s) >= -1e-9
    obs = instance_observables(g)
    for var in VARIANTS:
        assert obs[f"R_max_{var}"] >= -1e-9
    assert obs[f"R_min_{PRIMARY}"] >= -1e-9


def test_residual_zero_when_layers_equal(h):
    a, _ = normalized_layers(h, "mean")
    wa = lowest_eigs(a, 2)[0][1]
    for s in S_GRID:
        lam = lowest_eigs((1 - s) * a + s * a, 2)[0][1]
        assert abs(residual(lam, wa, wa, s)) < 1e-10


def test_dense_sparse_agree_at_504():
    g = higher_order_sbm(two_block_partition(504), 10, 9, 6, 0.4, seed=5)
    od = instance_observables(g, solver="dense")
    osp = instance_observables(g, solver="sparse")
    for key, val in od.items():
        assert osp[key] == pytest.approx(val, abs=1e-8), key


def test_observables_reproducible():
    g1 = higher_order_sbm(two_block_partition(204), 10, 9, 6, 0.3, seed=99)
    g2 = higher_order_sbm(two_block_partition(204), 10, 9, 6, 0.3, seed=99)
    assert instance_observables(g1) == instance_observables(g2)


def test_shared_slowest_mode_gives_zero_residual():
    n = 204
    blocks = two_block_partition(n)
    g = higher_order_sbm(blocks, 10, 9, 6, 0.0, seed=3)
    a, _ = normalized_layers(g, "mean")
    b = 2.0 * a
    wa = lowest_eigs(a, 2)[0][1]
    for s in (0.25, 0.5, 0.75):
        lam = lowest_eigs((1 - s) * a + s * b, 2)[0][1]
        assert abs(residual(lam, wa, 2 * wa, s)) < 1e-9


def test_endpoint_columns_are_opt_in(h):
    plain = instance_observables(h)
    full = instance_observables(h, endpoint=True)
    assert not any(k.startswith("zeta_endpoint") for k in plain)
    assert set(full) - set(plain) == {f"zeta_endpoint_{norm}" for norm in NORMS}
    for k in plain:
        assert full[k] == pytest.approx(plain[k], abs=1e-12)


def test_endpoint_slope_is_the_derivative_at_the_faster_layer():
    h = higher_order_sbm(two_block_partition(204), 10, 9, 6, 0.3, seed=5)
    a, b = normalized_layers(h, "mean")
    wa, va = lowest_eigs(a, 2, vectors=True)
    wb, vb = lowest_eigs(b, 2, vectors=True)
    rq_b_on_a = float(va[:, 1] @ (b @ va[:, 1]))
    rq_a_on_b = float(vb[:, 1] @ (a @ vb[:, 1]))
    eps = 1e-5
    for g in NORMS.values():
        slope = endpoint_slope(wa[1], g * wb[1], g * rq_b_on_a, rq_a_on_b)
        top = max(wa[1], g * wb[1])
        t = 1.0 - eps if g * wb[1] >= wa[1] else eps
        lam = lowest_eigs((1.0 - t) * a + t * g * b, 2)[0][1]
        assert (lam - top) / (eps * top) == pytest.approx(slope, abs=1e-3)


@pytest.mark.parametrize(("k2", "alpha"), [(4, 0.0), (4, 0.9), (6, 0.2), (12, 0.1), (12, 0.9)])
def test_endpoint_slope_sign_matches_a_fine_scan(k2, alpha):
    h = higher_order_sbm(two_block_partition(204), 10, 9, k2, alpha, seed=[9, k2, int(100 * alpha)])
    obs = instance_observables(h, endpoint=True)
    a, b = normalized_layers(h, "mean")
    ts = np.concatenate(
        [
            np.geomspace(1e-4, 0.02, 10),
            np.linspace(0.03, 0.97, 48),
            1.0 - np.geomspace(1e-4, 0.02, 10),
        ]
    )
    for norm, g in NORMS.items():
        top = max(obs["lam2_A"], g * obs["lam2_B"])
        sup = max(lowest_eigs((1.0 - t) * a + t * g * b, 2)[0][1] / top - 1.0 for t in ts)
        slope = obs[f"zeta_endpoint_{norm}"]
        if abs(slope) > 1e-2:
            assert (slope > 0) == (sup > 1e-9)


def test_disconnected_layer_is_flagged(h):
    with pytest.warns(RuntimeWarning, match="disconnected"):
        assert warn_if_disconnected(0.1, 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not warn_if_disconnected(0.08, 0.02)
        instance_observables(h)
