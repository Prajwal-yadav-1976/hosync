import numpy as np
import pytest

from hosync.structures import (
    GenerationError,
    higher_order_sbm,
    random_within_block_probability,
    split_in_block,
    two_block_partition,
    verify,
)

CASES = [
    (408, 4, 0.0),
    (408, 6, 0.42),
    (504, 9, 0.5),
    (504, 25, 0.98),
    (996, 16, 0.95),
    (408, 12, 0.73),
]


@pytest.mark.parametrize(("n", "k2", "alpha"), CASES)
def test_exact_degrees_and_split(n, k2, alpha):
    h = higher_order_sbm(two_block_partition(n), 10, 9, k2, alpha, seed=7)
    assert np.all(h.k1() == 10)
    assert np.all(h.k1_in() == 9)
    assert np.all(h.k2() == k2)
    k2_in = h.k2_in()
    assert set(np.unique(k2_in)) <= {int(np.floor(alpha * k2)), int(np.ceil(alpha * k2))}


@pytest.mark.parametrize(("n", "k2", "alpha"), CASES)
def test_no_degenerate_or_duplicate_hyperedges(n, k2, alpha):
    h = higher_order_sbm(two_block_partition(n), 10, 9, k2, alpha, seed=8)
    e = np.sort(h.edges, axis=1)
    assert np.all(e[:, 0] != e[:, 1])
    assert len(np.unique(e, axis=0)) == len(e)
    t = np.sort(h.triangles, axis=1)
    assert np.all((t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]))
    assert len(np.unique(t, axis=0)) == len(t)


@pytest.mark.parametrize(("n", "k2", "alpha"), CASES)
def test_realized_alpha_block(n, k2, alpha):
    h = higher_order_sbm(two_block_partition(n), 10, 9, k2, alpha, seed=9)
    assert abs(h.realized_alpha_block() - alpha) <= 3.0 / (n * k2) + 1e-12
    for b in (0, 1):
        idx = h.blocks2 == b
        assert abs(h.k2_in()[idx].mean() / k2 - alpha) <= 1.5 / (idx.sum() * k2) + 1e-12


def test_label_free_alignment_matches_target():
    n, k2 = 2004, 12
    blocks = two_block_partition(n)
    p0 = random_within_block_probability(blocks)
    for alpha in (0.0, 0.3, 0.6, 0.9):
        h = higher_order_sbm(blocks, 10, 9, k2, alpha, seed=10)
        n_tri = len(h.triangles)
        expected = alpha + (1 - alpha) * p0
        sd = np.sqrt((1 - alpha) * p0 * (1 - p0) / n_tri)
        assert abs(h.fraction_triangles_within_block() - expected) < 5 * sd + 1e-9


def test_separate_triadic_partition():
    n = 408
    blocks1 = two_block_partition(n)
    blocks2 = np.tile([0, 1], n // 2)
    h = higher_order_sbm(blocks1, 10, 9, 6, 0.9, blocks2=blocks2, seed=4)
    b = blocks2[h.triangles[h.tri_in_block]]
    assert np.all((b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2]))
    b1 = blocks1[h.edges[h.edge_in_block]]
    assert np.all(b1[:, 0] == b1[:, 1])


def test_seed_reproducibility():
    blocks = two_block_partition(504)
    h1 = higher_order_sbm(blocks, 10, 9, 9, 0.35, seed=123)
    h2 = higher_order_sbm(blocks, 10, 9, 9, 0.35, seed=123)
    h3 = higher_order_sbm(blocks, 10, 9, 9, 0.35, seed=124)
    np.testing.assert_array_equal(h1.edges, h2.edges)
    np.testing.assert_array_equal(h1.triangles, h2.triangles)
    assert not np.array_equal(h1.triangles, h3.triangles)


def test_alpha_one_rejected():
    with pytest.raises(ValueError):
        higher_order_sbm(two_block_partition(120), 10, 9, 6, 1.0, seed=0)


def test_verify_raises_on_tampering():
    h = higher_order_sbm(two_block_partition(120), 10, 9, 6, 0.5, seed=1)
    h.triangles[0, 1] = h.triangles[0, 0]
    with pytest.raises(GenerationError):
        verify(h)


def test_split_in_block_divisibility():
    rng = np.random.default_rng(0)
    blocks = two_block_partition(504)
    for k2 in (4, 6, 9, 12, 16, 25):
        for alpha in np.linspace(0, 0.98, 50):
            m = split_in_block(np.full(504, k2), alpha, blocks, 3, rng)
            for b in (0, 1):
                assert m[blocks == b].sum() % 3 == 0
