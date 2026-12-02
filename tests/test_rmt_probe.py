import numpy as np
import pytest

from hosync.observables import triadic_laplacian
from hosync.probes.rmt import (
    FINE_GRID,
    bbp_outlier,
    bbp_overlap,
    bulk_edges,
    bulk_observables,
    hypergraph_nonbacktracking,
    hypertree_cdf,
    hypertree_density,
    ihara_bass_eta,
    instance_seed,
    make_instance,
    outlier_observables,
    rho,
    tree_alpha_c_regular,
    tree_mu_threshold,
    tree_outlier,
    tree_overlap,
    tree_u_measure,
    tree_u_peak,
    triadic_adjacency,
)
from hosync.structures import ALPHA_GRID, higher_order_sbm, two_block_partition


@pytest.fixture(scope="module")
def small():
    return higher_order_sbm(two_block_partition(60), 4, 2, 4, 0.3, seed=3)


def test_adjacency_row_sums_and_laplacian_identity(small):
    a2 = triadic_adjacency(small.triangles, small.n_nodes).toarray()
    l2 = triadic_laplacian(small.triangles, small.n_nodes).toarray()
    np.testing.assert_array_equal(a2.sum(axis=1), 2 * small.k2())
    np.testing.assert_array_equal(l2, 2 * 4 * np.eye(small.n_nodes) - a2)


def test_ihara_bass_roots_are_nonbacktracking_eigenvalues(small):
    a2 = triadic_adjacency(small.triangles, small.n_nodes).toarray()
    nb = hypergraph_nonbacktracking(small.triangles, small.n_nodes).toarray()
    assert nb.shape == (4 * small.n_nodes, 4 * small.n_nodes)
    eta = np.linalg.eigvals(nb)
    for lam in np.linalg.eigvalsh(a2):
        for root in np.roots([1.0, -(lam - 1.0), rho(4)]):
            assert np.min(np.abs(eta - root)) < 1e-8


def test_ihara_bass_eta_inverts_tree_outlier():
    mu = np.array([6.5, 9.5, 20.0])
    lam = tree_outlier(mu, 9)
    np.testing.assert_allclose(ihara_bass_eta(lam, 9), mu - 2.0)
    assert np.isnan(ihara_bass_eta(bulk_edges(9)[1] - 0.1, 9))


@pytest.mark.parametrize("k2", [4, 9, 25])
def test_hypertree_density_normalized_on_support(k2):
    lo, hi = bulk_edges(k2)
    x = np.linspace(lo, hi, 200001)
    assert np.trapezoid(hypertree_density(x, k2), x) == pytest.approx(1.0, abs=1e-5)
    assert hypertree_density(hi + 0.1, k2) == pytest.approx(0.0, abs=1e-9)
    grid, cdf = hypertree_cdf(k2)
    assert cdf[0] == 0.0 and cdf[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("k2", [4, 12, 25])
def test_tree_forms_limits(k2):
    p = rho(k2)
    mu_c = tree_mu_threshold(k2)
    assert tree_outlier(mu_c + 1e-9, k2) == pytest.approx(bulk_edges(k2)[1], abs=1e-6)
    assert tree_overlap(mu_c + 1e-9, k2) == pytest.approx(0.0, abs=1e-6)
    assert tree_outlier(2.0 * k2, k2) == pytest.approx(2.0 * k2)
    assert tree_overlap(2.0 * k2, k2) == pytest.approx(1.0)
    assert tree_alpha_c_regular(k2) == pytest.approx(mu_c / (2.0 * k2))
    assert np.isnan(tree_outlier(mu_c - 0.1, k2))
    assert bbp_outlier(np.sqrt(p) + 1e-9, k2) == pytest.approx(2.0 * np.sqrt(p), abs=1e-6)
    assert bbp_overlap(0.5 * np.sqrt(p), k2) == 0.0


def test_dispersion_reduces_to_regular_forms():
    k2, mu, d = 6, 7.5, 0.06
    eta = mu - 2.0 * (1.0 - d)
    p = rho(k2)
    assert tree_outlier(mu, k2, dispersion=d) == pytest.approx(1.0 + eta + p / eta)
    expected = mu * (1.0 - p / eta**2) * eta / ((eta - 1.0) * (eta + 2.0))
    assert tree_overlap(mu, k2, dispersion=d) == pytest.approx(expected)
    assert tree_overlap(mu, k2, dispersion=d) < tree_overlap(eta + 2.0, k2)
    assert tree_mu_threshold(k2, dispersion=d) == pytest.approx(2.0 * (1.0 - d) + np.sqrt(p))


def test_u_measure_below_threshold_has_unit_mass():
    k2 = 9
    lo, hi = bulk_edges(k2)
    x = np.linspace(lo, hi, 200001)
    mu = 0.5 * tree_mu_threshold(k2)
    f = tree_u_measure(x, mu, k2)
    assert np.trapezoid(f, x) == pytest.approx(1.0, abs=1e-4)
    assert np.trapezoid(x * f, x) == pytest.approx(mu, abs=1e-3)
    assert lo < tree_u_peak(mu, k2) < hi


def test_seeds_match_pilot_on_alpha_grid():
    ss = instance_seed(504, 6, ALPHA_GRID[3], 2)
    assert list(ss.entropy) == [20261104, 6, 504, 6, 3, 2]
    assert set(ALPHA_GRID) <= set(FINE_GRID)
    fine = instance_seed(504, 6, 0.07, 2)
    assert fine.generate_state(4).tolist() != ss.generate_state(4).tolist()


def test_bulk_and_outlier_observables_consistent():
    h = make_instance(504, 6, 0.0, 0)
    obs, w = bulk_observables(h)
    assert obs["lam1_A2"] == pytest.approx(12.0)
    assert obs["l2_identity_err"] < 1e-9
    assert obs["lam2_L2"] == pytest.approx(12.0 - obs["lam2_A2"])
    assert len(w) == 504
    g = make_instance(504, 6, 0.8, 0)
    out, hist = outlier_observables(g, measure_bins=np.linspace(-10, 13, 47))
    assert out["mu"] == pytest.approx(2 * 6 * 0.8, rel=0.05)
    assert out["id_err_lam2_B"] < 1e-9
    assert out["id_err_ov_B"] < 1e-6
    assert out["best_rank"] == 1
    assert hist.sum() == pytest.approx(1.0 - out["ov2_lam1"])
