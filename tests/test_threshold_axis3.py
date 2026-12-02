import sys
from pathlib import Path

import numpy as np
import pytest

from hosync.observables import triadic_laplacian
from hosync.probes.axis3 import axis3_observables
from hosync.probes.rmt import bulk_edges, ihara_bass_eta, tree_overlap
from hosync.probes.threshold import (
    alpha_c_binomial,
    alpha_c_exact,
    alpha_c_poisson,
    alpha_c_split,
    alpha_rq,
    eta_excess,
    half_overlap_alpha,
    hyperedge_adjacency,
    leading_real_eigenvalues,
    perron_excess,
    reduced_nonbacktracking,
    size_biased_excess,
    split_dispersion,
    split_moments,
)
from hosync.structures import higher_order_sbm, two_block_partition
from hosync.structures.heterogeneous import (
    K_MIN,
    SPECS,
    degree_sequence,
    heterogeneous_degrees,
    rank_match,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_excess_degree_forms():
    assert size_biased_excess(np.full(10, 4)) == pytest.approx(3.0)
    assert eta_excess(np.full(10, 4)) == pytest.approx(6.0)
    assert perron_excess(np.full(10, 6)) == pytest.approx(10.0)
    for k in (4, 6, 12, 25):
        a = alpha_c_exact(k)
        assert 2 * (a * k - 1) ** 2 == pytest.approx(k - 1)
        assert alpha_c_poisson(k) < alpha_c_binomial(k) < a
    assert alpha_c_exact(6) == pytest.approx(0.43019, abs=1e-4)


def test_split_moments_match_the_generator():
    assert split_moments(0.5, 6) == pytest.approx((3.0, 9.0))
    m1, m2 = split_moments(0.45, 6)
    assert m1 == pytest.approx(2.7)
    assert m2 == pytest.approx(0.3 * 4 + 0.7 * 9)
    assert split_dispersion(0.45, 6) == pytest.approx(0.7 * 0.3 / 2.7)
    h = higher_order_sbm(two_block_partition(600), 6, 5, 6, 0.45, seed=11)
    m = h.k2_in().astype(float)
    assert set(np.unique(m)) <= {2.0, 3.0}
    assert m.mean() == pytest.approx(m1, abs=0.01)
    assert np.mean(m * m) == pytest.approx(m2, abs=0.05)


def test_alpha_c_split_and_half_overlap():
    expected_c = {4: 0.5405, 6: 0.4134, 9: 0.3333, 12: 0.2736, 16: 0.2300, 25: 0.1764}
    expected_h = {4: 0.5635, 6: 0.4445, 9: 0.3538, 12: 0.2970, 16: 0.2541, 25: 0.1961}
    for k in expected_c:
        a = alpha_c_split(k)
        assert a == pytest.approx(expected_c[k], abs=5e-5)
        assert a <= alpha_c_exact(k) + 1e-9
        m1, m2 = split_moments(a, k)
        assert (2.0 * (m2 / m1 - 1.0)) ** 2 == pytest.approx(2.0 * (k - 1), rel=1e-8)
        h = half_overlap_alpha(k)
        assert h == pytest.approx(expected_h[k], abs=5e-5)
        m1, m2 = split_moments(h, k)
        assert float(tree_overlap(2.0 * m1, k, dispersion=(m2 - m1 * m1) / m1)) == pytest.approx(
            0.25, abs=1e-9
        )
        flat = half_overlap_alpha(k, split=False)
        assert float(tree_overlap(2.0 * flat * k, k)) == pytest.approx(0.25, abs=1e-9)
        assert alpha_c_exact(k) < flat
    assert alpha_c_split(9) == pytest.approx(alpha_c_exact(9), abs=1e-8)


def test_alpha_rq_is_where_the_indicator_quotient_meets_the_bulk_edge():
    for k in (4, 6, 9, 12, 16, 25):
        a = alpha_rq(k)
        assert 2.0 * k * (1.0 - a) == pytest.approx(2.0 * k - bulk_edges(k)[1])
        assert alpha_c_exact(k) < a < 1.0
    assert alpha_rq(9) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        alpha_rq(6, r=4)
    n, k2, alpha = 2000, 12, 0.3
    u = np.where(two_block_partition(n) == 0, 1.0, -1.0)
    vals = []
    for seed in range(6):
        h = higher_order_sbm(two_block_partition(n), 6, 5, k2, alpha, seed=seed)
        l2 = triadic_laplacian(h.triangles, n)
        vals.append(float(u @ (l2 @ u)) / (n * k2))
    assert np.mean(vals) == pytest.approx(2.0 * (1.0 - alpha), abs=0.02)


def test_hyperedge_adjacency_matches_triadic_laplacian():
    h = higher_order_sbm(two_block_partition(60), 6, 5, 6, 0.5, seed=3)
    a2 = hyperedge_adjacency(h.triangles, 60).toarray()
    l2 = triadic_laplacian(h.triangles, 60).toarray()
    assert np.allclose(l2, np.diag(2.0 * h.k2()) - a2)


def test_reduced_nonbacktracking_matches_ihara_bass_on_regular_instance():
    n, k2 = 120, 6
    h = higher_order_sbm(two_block_partition(n), 6, 5, k2, 0.9, seed=4)
    w = leading_real_eigenvalues(reduced_nonbacktracking(h.triangles, n), k=6)
    a2 = hyperedge_adjacency(h.triangles, n).toarray()
    lam = np.sort(np.linalg.eigvalsh(a2))[::-1]
    assert w[0] == pytest.approx(2.0 * (k2 - 1), abs=1e-8)
    assert w[1] == pytest.approx(float(ihara_bass_eta(lam[1], k2)), abs=1e-6)


@pytest.mark.parametrize("spec", SPECS)
def test_degree_families_respect_minimum_and_mean(spec):
    rng = np.random.default_rng(0)
    k = degree_sequence(4000, 12, spec, rng)
    assert k.min() >= K_MIN
    assert k.mean() == pytest.approx(12, abs=0.6)


def test_heterogeneous_degrees_divisibility_and_coupling():
    rng = np.random.default_rng(1)
    blocks = two_block_partition(400)
    k1, k1_in, k2 = heterogeneous_degrees(blocks, 10, 12, "nb1.0", "comono", 0.9, rng)
    assert k1.sum() % 2 == 0 and k2.sum() % 3 == 0
    for b in (0, 1):
        assert k1_in[blocks == b].sum() % 2 == 0
    assert np.all((k1_in >= 0) & (k1_in <= k1))
    assert np.corrcoef(k1, k2)[0, 1] > 0.9
    lead = np.array([3, 1, 2])
    assert rank_match(lead, np.array([10, 20, 30]), rng).tolist() == [30, 10, 20]


def test_axis3_observables_on_heterogeneous_instance():
    rng = np.random.default_rng(2)
    blocks = two_block_partition(200)
    k1, k1_in, k2 = heterogeneous_degrees(blocks, 10, 6, "poi", "comono", 0.9, rng)
    h = higher_order_sbm(blocks, k1, k1_in, k2, 0.8, seed=5)
    out = axis3_observables(h)
    assert out["k2_min"] >= K_MIN
    assert 0.0 <= out["ov_B_u2"] <= 1.0 and 0.0 <= out["ov_dcB_u2"] <= 1.0
    assert out["nb_perron"] == pytest.approx(out["mu1_pred"], rel=0.15)
    assert out["detectable_pred"]
    assert out["flag"] in {"aligned", "partial", "misaligned", "peripheral"}


def test_axis3_rows_share_one_header():
    import axis3_heterogeneity as a3

    row_a = a3.run_task(a3.QUICK, "A", 204, 6, 2, 1, 0)
    row_b = a3.run_task(a3.QUICK, "B", 204, 12, 2, 1, 0)
    assert "failed" not in row_a and "failed" not in row_b
    assert list(row_a) == list(row_b)


def test_sym_variant_equals_diag_for_homogeneous_degrees():
    from hosync.observables import instance_observables, sym_observables
    from hosync.observables.spectral import pairwise_laplacian

    h = higher_order_sbm(two_block_partition(120), 10, 9, 6, 0.6, seed=7)
    l1 = pairwise_laplacian(h.edges, 120)
    l2 = triadic_laplacian(h.triangles, 120)
    sym = sym_observables(l1, l2)
    ref = instance_observables(h)
    assert sym["R_max_sumB_sym"] == pytest.approx(ref["R_max_sumB_diag"], abs=1e-9)
    assert sym["zeta_max_sumB_sym"] == pytest.approx(ref["zeta_max_sumB_diag"], abs=1e-9)
    assert sym["R_max_sumB_sym"] >= -1e-12


def test_null_rewire_keeps_both_degree_sequences():
    from collections import Counter

    import realdata_null as rn
    from hosync.empirical import build_two_layer

    h = higher_order_sbm(two_block_partition(120), 10, 9, 6, 0.6, seed=8)
    counts = Counter(map(tuple, np.sort(h.edges, axis=1).tolist()))
    counts.update(map(tuple, np.sort(h.triangles, axis=1).tolist()))
    tl = build_two_layer(counts, None, min_k2=3)
    null = rn.rewire(tl, "both", np.random.default_rng(0))
    n = tl.n_nodes
    for x, y in ((tl.triangles, null.triangles), (tl.edges, null.edges)):
        assert np.array_equal(
            np.bincount(x.ravel(), minlength=n), np.bincount(y.ravel(), minlength=n)
        )
    assert len({tuple(sorted(t)) for t in null.triangles.tolist()}) == len(null.triangles)
    assert all(len(set(t)) == 3 for t in null.triangles.tolist())


def test_sym_ground_states_and_lambda1_bound():
    from hosync.observables import sym_observables
    from hosync.observables.spectral import pairwise_laplacian

    rng = np.random.default_rng(9)
    blocks = two_block_partition(240)
    k1, k1_in, k2 = heterogeneous_degrees(blocks, 10, 12, "nb1.0", "indep", 0.9, rng)
    h = higher_order_sbm(blocks, k1, k1_in, k2, 0.7, seed=10)
    out = sym_observables(pairwise_laplacian(h.edges, 240), triadic_laplacian(h.triangles, 240))
    assert out["ground_cos_sym"] < 0.99
    assert 1e-6 < out["lam1_max_sumB_sym"] <= out["lam1_bound_max_sumB_sym"] + 1e-12

    hom = higher_order_sbm(two_block_partition(120), 10, 9, 6, 0.6, seed=11)
    out = sym_observables(pairwise_laplacian(hom.edges, 120), triadic_laplacian(hom.triangles, 120))
    assert out["ground_cos_sym"] == pytest.approx(1.0)
    assert out["lam1_max_sumB_sym"] < 1e-10
    assert out["R_min_sumB_sym"] >= -1e-10


def test_axis3_append_rows_refuses_an_older_header(tmp_path):
    import axis3_heterogeneity as a3

    path = tmp_path / "instances.csv"
    a3.append_rows(path, [{"part": "A", "x": 1}])
    with pytest.raises(SystemExit, match="older version"):
        a3.append_rows(path, [{"part": "A", "x": 2, "new_col": 3}])


def test_ritz_curves_bound_and_full_basis_equality():
    from hosync.observables import VARIANTS, mixture_curves, normalized_layers, ritz_curves

    blocks = two_block_partition(80)
    h = higher_order_sbm(blocks, 10, 9, 6, 0.8, seed=14)
    a, b = normalized_layers(h, "mean")
    k1, k2 = float(h.k1().mean()), float(h.k2().mean())
    exact = mixture_curves(a, b, k1, k2)
    full = np.linalg.svd(np.eye(80) - 1.0 / 80)[0][:, :79]
    eq = ritz_curves(a, b, full, k1, k2)
    cells = (blocks[:, None] == np.array([0, 1])[None, :]).astype(float)
    bound = ritz_curves(a, b, cells, k1, k2)
    for v in VARIANTS:
        assert np.allclose(eq[v][0], exact[v][0], atol=1e-8)
        assert np.all(bound[v][0] >= exact[v][0] - 1e-9)
        assert np.all(bound[v][1] >= exact[v][1] - 1e-9)
