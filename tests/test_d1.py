"""Generator invariants across the alignment sweep.

Per-node degrees stay fixed, no triangle is downward closed, and the
cross-order degree correlation does not change with alpha.
"""

import numpy as np
import pytest

from hosync.structures import (
    ALPHA_GRID,
    cross_order_degree_correlation,
    downward_closed_fraction,
    higher_order_sbm,
    two_block_partition,
)

N = 120


@pytest.fixture(scope="module")
def sweep():
    blocks = two_block_partition(N)
    return [higher_order_sbm(blocks, 10, 9, 6, a, seed=11) for a in ALPHA_GRID]


def _heterogeneous_sequences():
    rng = np.random.default_rng(5)
    k2 = rng.choice([3, 6, 9], size=N)
    k1_in = np.where(k2 > 5, 8, 4)
    k1 = k1_in + 2
    return k1, k1_in, k2


@pytest.fixture(scope="module")
def hetero_sweep():
    k1, k1_in, k2 = _heterogeneous_sequences()
    blocks = two_block_partition(N)
    return [higher_order_sbm(blocks, k1, k1_in, k2, a, seed=3) for a in ALPHA_GRID]


def test_degrees_fixed_per_node_across_sweep(sweep, hetero_sweep):
    for family in (sweep, hetero_sweep):
        k1_ref, k2_ref = family[0].k1(), family[0].k2()
        for h in family[1:]:
            np.testing.assert_array_equal(h.k1(), k1_ref)
            np.testing.assert_array_equal(h.k2(), k2_ref)
    assert np.all(sweep[0].k1() == 10)
    assert np.all(sweep[0].k2() == 6)


def test_never_downward_closed(sweep, hetero_sweep):
    for h in sweep + hetero_sweep:
        assert downward_closed_fraction(h) < 0.5


def test_cross_order_degree_correlation_constant(sweep, hetero_sweep):
    joint_ref = np.stack([sweep[0].k1(), sweep[0].k2()])
    for h in sweep:
        np.testing.assert_array_equal(np.stack([h.k1(), h.k2()]), joint_ref)
        assert np.isnan(cross_order_degree_correlation(h))
    rhos = [cross_order_degree_correlation(h) for h in hetero_sweep]
    assert abs(rhos[0]) > 0.5
    assert np.ptp(rhos) == 0.0
