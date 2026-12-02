import numpy as np
import pytest
import xgi

from hosync.empirical import (
    MISSING_LABEL,
    alignment_label,
    build_two_layer,
    counts_from_xgi,
    degree_corrected_modes,
    guess_label_attribute,
    node_attribute_labels,
    screen_flag,
    subspace_sin2,
    two_layer_observables,
)
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian
from hosync.structures import higher_order_sbm, swap_partition, two_block_partition


def toy_hypergraph():
    h = xgi.Hypergraph()
    h.add_nodes_from(
        [
            ("a", {"classname": "x", "name": "Ann"}),
            ("b", {"classname": "y", "name": "Bob"}),
            ("c", {"classname": "x", "name": "Cy"}),
            ("d", {"name": "Di"}),
        ]
    )
    h.add_edges_from([["a", "b"], ["a", "b"], ["a", "b", "c"], ["d"], ["c", "d"]])
    return h


def sbm_to_xgi(h, labels):
    hg = xgi.Hypergraph()
    hg.add_nodes_from([(i, {"classname": int(labels[i])}) for i in range(h.n_nodes)])
    hg.add_edges_from([list(map(int, e)) for e in h.edges])
    hg.add_edges_from([list(map(int, t)) for t in h.triangles])
    return hg


def test_counts_from_xgi_keeps_multiplicity_and_drops_singletons():
    counts, order = counts_from_xgi(toy_hypergraph())
    assert order == ["a", "b", "c", "d"]
    assert counts[(0, 1)] == 2
    assert counts[(0, 1, 2)] == 1
    assert counts[(2, 3)] == 1
    assert all(len(e) >= 2 for e in counts)


def test_build_two_layer_without_triangles_raises_value_error():
    h = xgi.Hypergraph()
    h.add_nodes_from([(i, {"party": "x" if i % 2 else "y"}) for i in range(8)])
    h.add_edges_from([[0, 1], [1, 2], [0, 1, 2, 3, 4], [4, 5, 6, 7]])
    counts, order = counts_from_xgi(h)
    labels, _ = node_attribute_labels(h, order, "party")
    with pytest.raises(ValueError, match="size-3"):
        build_two_layer(counts, labels)


def test_guess_label_attribute_prefers_known_keys_and_skips_name():
    assert guess_label_attribute(toy_hypergraph()) == "classname"
    h = xgi.Hypergraph()
    h.add_nodes_from([(i, {"name": f"n{i}"}) for i in range(4)])
    assert guess_label_attribute(h) is None


def test_node_attribute_labels_gives_missing_its_own_class():
    hg = toy_hypergraph()
    _, order = counts_from_xgi(hg)
    labels, n_missing = node_attribute_labels(hg, order, "classname")
    assert n_missing == 1
    assert labels[0] == labels[2] != labels[1]
    assert len(set(labels.tolist())) == 3
    assert MISSING_LABEL == "<missing>"


@pytest.mark.parametrize(
    "sin2, pn_a, pn_b, dm_a, dm_b, flag",
    [
        (0.02, 200.0, 180.0, 1.0, 1.0, "aligned"),
        (0.9, 200.0, 180.0, 1.0, 1.0, "misaligned"),
        (0.2, 200.0, 180.0, 1.0, 1.0, "partial"),
        (0.99, 200.0, 1.2, 1.0, 1.0, "peripheral"),
        (0.99, 200.0, 40.0, 1.0, 0.3, "peripheral"),
    ],
)
def test_screen_flag(sin2, pn_a, pn_b, dm_a, dm_b, flag):
    assert screen_flag(sin2, pn_a, pn_b, dm_a, dm_b) == flag
    assert alignment_label(0.05) == "aligned"


def test_subspace_sin2_identical_and_orthogonal():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((50, 3))
    assert np.allclose(subspace_sin2(u, u @ rng.standard_normal((3, 3))), 0.0, atol=1e-10)
    e = np.eye(50)
    assert np.allclose(subspace_sin2(e[:, :2], e[:, 2:4]), 1.0)


def test_degree_corrected_mode_ignores_a_pendant_node():
    blocks = two_block_partition(120)
    h = higher_order_sbm(blocks, 20, 16, 6, 0.5, seed=2)
    edges = np.vstack([h.edges, [[0, 120]]])
    lap = pairwise_laplacian(edges, 121)
    deg = np.asarray(lap.diagonal())
    plain = np.linalg.eigh(lap.toarray())[1][:, 1]
    dc = degree_corrected_modes(lap, deg, 1)[:, 0]
    u = np.append(np.where(blocks == 0, 1.0, -1.0), 0.0) / np.sqrt(120)
    assert abs(plain[120]) > 0.9
    assert abs(dc @ u) > 0.9


def screen(p):
    blocks1 = two_block_partition(240)
    rng = np.random.default_rng(5)
    blocks2, _ = swap_partition(blocks1, p, rng) if p > 0 else (blocks1, 0)
    h = higher_order_sbm(blocks1, 10, 9, 12, 0.9, blocks2=blocks2, seed=11)
    hg = sbm_to_xgi(h, blocks1)
    counts, order = counts_from_xgi(hg)
    labels, _ = node_attribute_labels(hg, order, guess_label_attribute(hg))
    obs = two_layer_observables(build_two_layer(counts, labels, min_k2=3))
    return obs, obs["flag"]


def test_screen_separates_aligned_from_misaligned_planted_partitions():
    aligned, flag_aligned = screen(0.0)
    misaligned, flag_misaligned = screen(0.5)
    assert flag_aligned == "aligned"
    assert flag_misaligned == "misaligned"
    assert aligned["mesoscale_flag"] == "aligned"
    assert misaligned["mesoscale_flag"] == "misaligned"
    assert aligned["dc_n_shared"] >= 1
    assert misaligned["dc_sin2_fiedler"] > 0.3
    assert aligned["class_span_v2_A"] > 0.9
    assert misaligned["R_max_sumB_mean"] > 5 * aligned["R_max_sumB_mean"]


def test_load_xgi_cached_retries_then_reads_cache(tmp_path, monkeypatch):
    from hosync.empirical import load_xgi_cached

    calls = []

    def flaky(name):
        calls.append(name)
        if len(calls) < 3:
            raise ConnectionError("dropped")
        return toy_hypergraph()

    monkeypatch.setattr(xgi, "load_xgi_data", flaky)
    h = load_xgi_cached("toy", cache_dir=tmp_path, attempts=5, wait=0.0)
    assert len(calls) == 3 and (tmp_path / "toy.pkl").exists()
    again = load_xgi_cached("toy", cache_dir=tmp_path, attempts=5, wait=0.0)
    assert len(calls) == 3
    assert again.num_edges == h.num_edges
    monkeypatch.setattr(xgi, "load_xgi_data", lambda name: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        load_xgi_cached("other", cache_dir=tmp_path, attempts=2, wait=0.0)


def test_permute_triadic_keeps_layer_spectrum_and_binned_keeps_degrees():
    from hosync.empirical import degree_binned_permutation, permute_triadic

    blocks = two_block_partition(120)
    h = higher_order_sbm(blocks, 10, 9, 6, 0.9, seed=12)
    tl = build_two_layer(*counts_from_xgi(sbm_to_xgi(h, blocks))[:1], None, min_k2=3)
    rng = np.random.default_rng(0)
    n = tl.n_nodes
    perm = rng.permutation(n)
    pt = permute_triadic(tl, perm)
    l_old = triadic_laplacian(tl.triangles, n).toarray()
    l_new = triadic_laplacian(pt.triangles, n).toarray()
    assert np.allclose(np.linalg.eigvalsh(l_old), np.linalg.eigvalsh(l_new))
    assert np.allclose(l_new, l_old[np.ix_(perm, perm)])
    d2 = np.bincount(tl.triangles.ravel(), minlength=n)
    bp = degree_binned_permutation(d2, 4, rng)
    assert sorted(bp.tolist()) == list(range(n))
    assert np.max(np.abs(d2[bp] - d2)) <= np.ptp(d2)
    assert np.mean(np.abs(d2[bp] - d2)) < np.mean(np.abs(d2[perm] - d2)) + 1e-12


def test_inspect_reports_aligned_signs_and_times():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import realdata_inspect as ri

    blocks = two_block_partition(120)
    h = higher_order_sbm(blocks, 10, 9, 6, 0.9, seed=13)
    hg = xgi.Hypergraph()
    hg.add_nodes_from(range(120))
    for e in list(map(list, h.edges)) + list(map(list, h.triangles)):
        t = 10.0 if blocks[e[0]] == 0 else 20.0
        hg.add_edge([int(v) for v in e], timestamp=t)
    counts, order = counts_from_xgi(hg)
    tl = build_two_layer(counts, None, min_k2=3)
    rep = ri.inspect(tl, hg, order)
    assert rep["sign_table_mean_norm"]["agree_fraction"] > 0.9
    assert rep["time_key"] == "timestamp"
    meds = sorted(v["median"] for v in rep["times_by_sign_v2A"].values())
    assert meds[0] < meds[-1]
    assert rep["nmi_sign_v2A_vs_sign_v2B"] > 0.6
    mino = rep["minority_sides_in_louvain_pairwise"]["v2_A"]
    assert mino["minority_size"] == sum(c["members_in_side"] for c in mino["per_community"])
