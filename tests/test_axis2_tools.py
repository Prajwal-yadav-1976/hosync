import numpy as np
import pytest

from hosync.observables import (
    block_indicator,
    centered_indicator_basis,
    lowest_eigs,
    normalized_layers,
    ritz_lowest,
    span_fraction,
    two_mode_residual,
)
from hosync.structures import higher_order_sbm, swap_partition, two_block_partition


@pytest.mark.parametrize("p", [0.0, 0.05, 0.25, 0.5])
def test_swap_partition_moves_equal_numbers(p):
    n = 996
    b1 = two_block_partition(n)
    b2, m = swap_partition(b1, p, np.random.default_rng(0))
    assert m == round(p * n / 2)
    assert np.bincount(b2).tolist() == [n // 2, n // 2]
    assert int(np.sum(b1 != b2)) == 2 * m
    overlap = abs(block_indicator(b1) @ block_indicator(b2))
    assert overlap == pytest.approx(1 - 4 * m / n)


def test_centered_indicator_basis_and_span_fraction():
    labels = np.repeat([0, 1, 2, 3], [10, 20, 30, 40])
    q = centered_indicator_basis(labels)
    assert q.shape == (100, 3)
    np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(q.T @ np.ones(100), 0.0, atol=1e-12)
    v = np.where(labels < 2, 1.0, -1.0)
    v -= v.mean()
    assert span_fraction(v, q) == pytest.approx(1.0)
    w = np.random.default_rng(1).standard_normal(100)
    assert 0.0 <= span_fraction(w, q) <= 1.0


def test_ritz_value_bounds_lambda2():
    n = 204
    b1 = two_block_partition(n)
    b2, _ = swap_partition(b1, 0.3, np.random.default_rng(2))
    h = higher_order_sbm(b1, 10, 9, 6, 0.9, blocks2=b2, seed=3)
    a, b = normalized_layers(h, "mean")
    q = centered_indicator_basis(2 * b1 + b2)
    s_grid = (0.2, 0.5, 0.8)
    for s, ritz in zip(s_grid, ritz_lowest(a, b, q, s_grid), strict=True):
        lam = lowest_eigs((1 - s) * a + s * b, 2)[0][1]
        assert ritz >= lam - 1e-10


def test_two_mode_residual_limits():
    assert two_mode_residual(0.1, 0.5, 0.2, 0.8, 0.0, 0.5) == pytest.approx(0.0, abs=1e-12)
    vals = [two_mode_residual(0.1, 0.5, 0.2, 0.8, x, 0.5) for x in np.linspace(0, 1, 11)]
    assert min(vals) >= -1e-12
    assert np.all(np.diff(vals) >= -1e-12)
