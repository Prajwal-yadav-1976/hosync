import numpy as np
import pytest

from hosync.structures import GenerationError, higher_order_sbm, two_block_partition, verify


@pytest.mark.parametrize("k2", [4, 6, 9, 12, 16, 25])
@pytest.mark.parametrize("alpha", [0.0, 0.35, 0.8])
@pytest.mark.parametrize("span", [0.3, 1.0])
def test_span_mode_exact_degrees_and_spanning(k2, alpha, span):
    n = 204
    h = higher_order_sbm(two_block_partition(n), 10, 9, k2, alpha, seed=5, span=span)
    assert np.all(h.k2() == k2)
    assert np.all(h.k1() == 10)
    b = h.blocks2[h.triangles[h.tri_spanning]]
    assert not np.any((b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2]))
    t = np.sort(h.triangles, axis=1)
    assert len(np.unique(t, axis=0)) == len(t)
    assert abs(h.realized_alpha_block() - alpha) <= 3.0 / (n * k2) + 1e-12


def test_full_span_leaves_only_in_block_triangles_inside_blocks():
    h = higher_order_sbm(two_block_partition(996), 10, 9, 12, 0.5, seed=1, span=1.0)
    assert h.fraction_triangles_within_block() == pytest.approx(h.realized_alpha_block())


def test_span_zero_reproduces_default():
    b = two_block_partition(408)
    h0 = higher_order_sbm(b, 10, 9, 6, 0.4, seed=17)
    h1 = higher_order_sbm(b, 10, 9, 6, 0.4, seed=17, span=0.0)
    np.testing.assert_array_equal(h0.triangles, h1.triangles)
    np.testing.assert_array_equal(h0.edges, h1.edges)


def test_span_verify_catches_tampering():
    h = higher_order_sbm(two_block_partition(120), 10, 9, 6, 0.0, seed=2, span=1.0)
    i = int(np.flatnonzero(h.tri_spanning)[0])
    same = np.flatnonzero(h.blocks2 == h.blocks2[h.triangles[i, 0]])
    h.triangles[i] = same[:3]
    with pytest.raises(GenerationError):
        verify(h)
