import numpy as np
import pytest

from hosync.probes.rmt import hypergraph_nonbacktracking, ihara_bass_eta
from hosync.probes.threshold import (
    alpha_c_exact,
    hyperedge_adjacency,
    leading_real_eigenvalues,
    reduced_nonbacktracking,
)
from hosync.structures import two_block_partition
from hosync.structures.uniform import uniform_layer


@pytest.mark.parametrize("r", [3, 4])
def test_exact_degrees_and_in_block_fraction(r):
    n, k, alpha = 420, 7, 0.4
    blocks = two_block_partition(n)
    he, m = uniform_layer(blocks, k, alpha, r, seed=1)
    assert he.shape[1] == r
    assert np.all(np.bincount(he.ravel(), minlength=n) == k)
    same = np.all(blocks[he] == blocks[he[:, :1]], axis=1)
    expected = m.sum() + (n * k - m.sum()) * 2.0 ** (1 - r)
    assert same.sum() * r == pytest.approx(expected, rel=0.08)
    assert abs(m.mean() / k - alpha) < 0.02


def test_three_blocks():
    n = 600
    blocks = np.repeat(np.arange(3), n // 3)
    he, m = uniform_layer(blocks, 9, 0.5, 3, seed=2)
    assert np.all(np.bincount(he.ravel(), minlength=n) == 9)
    assert abs(m.mean() / 9 - 0.5) < 0.02


def test_stephan_zhu_lemma_for_four_uniform():
    n, k, r = 40, 4, 4
    he, _ = uniform_layer(two_block_partition(n), k, 0.5, r, seed=3)
    m = len(he)
    full = list(np.linalg.eigvals(hypergraph_nonbacktracking(he, n).toarray()))
    red = np.linalg.eigvals(reduced_nonbacktracking(he, n).toarray())
    rest = list(np.r_[red, np.ones((r - 1) * m - n), -(r - 1) * np.ones(m - n)])
    assert len(full) == len(rest)
    worst = 0.0
    for x in full:
        j = int(np.argmin(np.abs(np.array(rest) - x)))
        worst = max(worst, abs(rest.pop(j) - x))
    assert worst < 1e-6


@pytest.mark.parametrize("r", [3, 4, 5])
def test_determinant_identity_heterogeneous(r):
    rng = np.random.default_rng(5 + r)
    n = 30
    he = np.array(sorted({tuple(sorted(rng.choice(n, r, replace=False))) for _ in range(45)}))
    m = len(he)
    nb = hypergraph_nonbacktracking(he, n).toarray()
    a = hyperedge_adjacency(he, n).toarray()
    d = np.diag(np.bincount(he.ravel(), minlength=n).astype(float))
    eye = np.eye(n)
    for _ in range(4):
        z = complex(*(2.0 * rng.standard_normal(2)))
        lhs = np.linalg.slogdet(nb - z * np.eye(len(nb)))[1]
        red = z * z * eye - z * (a - (r - 2) * eye) + (r - 1) * (d - eye)
        rhs = (
            ((r - 1) * m - n) * np.log(abs(z - 1))
            + (m - n) * np.log(abs(z + r - 1))
            + np.linalg.slogdet(red)[1]
        )
        assert lhs == pytest.approx(rhs, rel=1e-10)


def test_ihara_bass_for_four_uniform_above_threshold():
    n, k, r = 400, 7, 4
    alpha = alpha_c_exact(k, r) + 0.35
    he, _ = uniform_layer(two_block_partition(n), k, alpha, r, seed=4)
    w = leading_real_eigenvalues(reduced_nonbacktracking(he, n), k=6)
    a = hyperedge_adjacency(he, n).toarray()
    lam = np.sort(np.linalg.eigvalsh(a))[::-1]
    assert w[0] == pytest.approx((r - 1) * (k - 1), abs=1e-8)
    assert w[1] == pytest.approx(float(ihara_bass_eta(lam[1], k, r)), abs=1e-6)
