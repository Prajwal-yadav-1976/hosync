"""Two-block higher-order SBM with exact per-node pairwise and triadic degrees.

Hyperedges are kept as sparse integer lists: ``edges`` has shape (E, 2) and
``triangles`` has shape (T, 3). Dense adjacency tensors are never built.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

ALPHA_GRID = tuple(np.round(np.arange(0.0, 0.951, 0.05), 2).tolist()) + (0.98,)


class GenerationError(RuntimeError):
    """Raised when exact degrees or the requested alignment cannot be realized."""


@dataclass
class HigherOrderSBM:
    """A realized pairwise plus triadic two-block structure."""

    n_nodes: int
    edges: np.ndarray
    triangles: np.ndarray
    edge_in_block: np.ndarray
    tri_in_block: np.ndarray
    blocks1: np.ndarray
    blocks2: np.ndarray
    alpha_block: float
    seed: int | None
    params: dict = field(default_factory=dict)
    tri_spanning: np.ndarray | None = None

    def k1(self) -> np.ndarray:
        """Pairwise degree of every node."""
        return np.bincount(self.edges.ravel(), minlength=self.n_nodes)

    def k2(self) -> np.ndarray:
        """Triadic degree (number of triangles) of every node."""
        return np.bincount(self.triangles.ravel(), minlength=self.n_nodes)

    def k1_in(self) -> np.ndarray:
        """Number of in-block-matched pairwise stubs of every node."""
        return np.bincount(self.edges[self.edge_in_block].ravel(), minlength=self.n_nodes)

    def k2_in(self) -> np.ndarray:
        """Number of in-block-matched triangle stubs of every node."""
        return np.bincount(self.triangles[self.tri_in_block].ravel(), minlength=self.n_nodes)

    def realized_alpha_block(self) -> float:
        """Fraction of triangle stubs that were matched inside their own block."""
        return float(self.tri_in_block.sum() / len(self.triangles))

    def fraction_triangles_within_block(self) -> float:
        """Label-free fraction of triangles whose three nodes share a triadic block."""
        b = self.blocks2[self.triangles]
        return float(np.mean((b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2])))


def two_block_partition(n_nodes: int) -> np.ndarray:
    """Labels 0 for the first half of the nodes and 1 for the second half."""
    if n_nodes % 2:
        raise ValueError("n_nodes must be even for two equal blocks")
    return np.repeat(np.array([0, 1]), n_nodes // 2)


def swap_partition(
    blocks: np.ndarray, p: float, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """Move round(p * N / 2) random nodes from each of two blocks to the other.

    A fraction p of all nodes changes block, equal numbers each way, so block
    sizes are preserved and the +-1 indicators overlap by 1 - 2 m / (N / 2)
    for equal blocks. Returns the new labels and m, the number moved each way.
    """
    blocks = np.asarray(blocks, dtype=np.int64)
    labels = np.unique(blocks)
    if len(labels) != 2:
        raise ValueError("swap_partition needs exactly two blocks")
    idx0 = np.flatnonzero(blocks == labels[0])
    idx1 = np.flatnonzero(blocks == labels[1])
    m = int(round(p * len(blocks) / 2))
    if m > min(len(idx0), len(idx1)):
        raise ValueError("p too large for the block sizes")
    out = blocks.copy()
    out[rng.choice(idx0, size=m, replace=False)] = labels[1]
    out[rng.choice(idx1, size=m, replace=False)] = labels[0]
    return out, m


def random_within_block_probability(blocks: np.ndarray) -> float:
    """Probability that a uniformly random node triple lies inside one block."""
    n = len(blocks)
    total = n * (n - 1) * (n - 2)
    inside = sum(int(c) * (int(c) - 1) * (int(c) - 2) for c in np.bincount(blocks))
    return inside / total


def split_in_block(
    k: np.ndarray, alpha: float, blocks: np.ndarray, divisor: int, rng: np.random.Generator
) -> np.ndarray:
    """Assign floor or ceil of alpha * k_i in-block stubs per node.

    Within each block the number of ceil nodes is chosen so the block total is
    the multiple of ``divisor`` nearest to alpha times the block's stub count.
    """
    k = np.asarray(k, dtype=np.int64)
    target = alpha * k
    lo = np.floor(target + 1e-12).astype(np.int64)
    hi = np.ceil(target - 1e-12).astype(np.int64)
    m = lo.copy()
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        frac_idx = idx[hi[idx] > lo[idx]]
        base = int(lo[idx].sum())
        ideal = float(target[idx].sum())
        options = [t for t in range(base, base + len(frac_idx) + 1) if t % divisor == 0]
        if not options:
            raise GenerationError(
                f"block {b}: no in-block stub total divisible by {divisor} "
                f"between {base} and {base + len(frac_idx)}"
            )
        total = min(options, key=lambda t: (abs(t - ideal), t))
        extra = total - base
        if extra:
            m[rng.choice(frac_idx, size=extra, replace=False)] += 1
    return m


def _pair_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _tri_key(t) -> tuple[int, int, int]:
    return tuple(sorted((int(t[0]), int(t[1]), int(t[2]))))


def _repair_pairs(pools: list[np.ndarray], rng: np.random.Generator, max_tries: int) -> None:
    """Remove self-loops and duplicate edges by degree-preserving switches in place."""
    count: Counter = Counter()
    for pool in pools:
        for a, b in pool:
            count[_pair_key(int(a), int(b))] += 1
    seen: set = set()
    bad = []
    for p, pool in enumerate(pools):
        for i, (a, b) in enumerate(pool):
            key = _pair_key(int(a), int(b))
            if a == b or key in seen:
                bad.append((p, i))
            seen.add(key)
    tries = 0
    while bad:
        p, i = bad.pop()
        pool = pools[p]
        a, b = int(pool[i, 0]), int(pool[i, 1])
        if a != b and count[_pair_key(a, b)] == 1:
            continue
        fixed = False
        while not fixed:
            tries += 1
            if tries > max_tries:
                raise GenerationError("pairwise repair did not converge; exact degrees not reached")
            if len(pool) < 2:
                raise GenerationError("pairwise pool too small to repair")
            j = int(rng.integers(len(pool)))
            if j == i:
                continue
            c, d = int(pool[j, 0]), int(pool[j, 1])
            if rng.random() < 0.5:
                c, d = d, c
            new1, new2 = (a, d), (c, b)
            if new1[0] == new1[1] or new2[0] == new2[1]:
                continue
            k_old1, k_old2 = _pair_key(a, b), _pair_key(c, d)
            k_new1, k_new2 = _pair_key(*new1), _pair_key(*new2)
            if k_new1 == k_new2:
                continue
            count[k_old1] -= 1
            count[k_old2] -= 1
            if count[k_new1] > 0 or count[k_new2] > 0:
                count[k_old1] += 1
                count[k_old2] += 1
                continue
            count[k_new1] += 1
            count[k_new2] += 1
            pool[i] = new1
            pool[j] = new2
            fixed = True


def _repair_triangles(
    pools: list[np.ndarray],
    rng: np.random.Generator,
    max_tries: int,
    blocks: np.ndarray | None = None,
    preserve: frozenset = frozenset(),
) -> None:
    """Remove degenerate and duplicate triangles by degree-preserving switches in place.

    In pools listed in ``preserve`` a switch only exchanges nodes of the same
    block, so the block composition of every triangle is kept.
    """
    count: Counter = Counter()
    for pool in pools:
        for t in pool:
            count[_tri_key(t)] += 1
    seen: set = set()
    bad = []
    for p, pool in enumerate(pools):
        for i, t in enumerate(pool):
            key = _tri_key(t)
            if len(set(key)) < 3 or key in seen:
                bad.append((p, i))
            seen.add(key)
    tries = 0
    while bad:
        p, i = bad.pop()
        pool = pools[p]
        key_i = _tri_key(pool[i])
        if len(set(key_i)) == 3 and count[key_i] == 1:
            continue
        fixed = False
        while not fixed:
            tries += 1
            if tries > max_tries:
                raise GenerationError("triadic repair did not converge; exact degrees not reached")
            if len(pool) < 2:
                raise GenerationError("triadic pool too small to repair")
            j = int(rng.integers(len(pool)))
            if j == i:
                continue
            t1 = pool[i].copy()
            t2 = pool[j].copy()
            distinct_before = len(set(t1.tolist()))
            if distinct_before < 3:
                vals, cnt = np.unique(t1, return_counts=True)
                repeated = vals[cnt > 1][0]
                x = int(rng.choice(np.flatnonzero(t1 == repeated)))
            else:
                x = int(rng.integers(3))
            if p in preserve:
                cand = np.flatnonzero(blocks[t2] == blocks[t1[x]])
                if len(cand) == 0:
                    continue
                y = int(rng.choice(cand))
            else:
                y = int(rng.integers(3))
            t1[x], t2[y] = t2[y], t1[x]
            k1n, k2n = _tri_key(t1), _tri_key(t2)
            focal_valid = len(set(k1n)) == 3
            if len(set(k2n)) < 3 or k1n == k2n:
                continue
            if not focal_valid and len(set(k1n)) <= distinct_before:
                continue
            k1o, k2o = _tri_key(pool[i]), _tri_key(pool[j])
            count[k1o] -= 1
            count[k2o] -= 1
            if count[k2n] > 0 or (focal_valid and count[k1n] > 0):
                count[k1o] += 1
                count[k2o] += 1
                continue
            count[k1n] += 1
            count[k2n] += 1
            pool[i] = t1
            pool[j] = t2
            fixed = focal_valid


def _spanning_triangles(
    stubs: np.ndarray, blocks: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Match stubs into triangles holding nodes of both of two blocks (AAB and ABB)."""
    labels = np.unique(blocks)
    if len(labels) != 2:
        raise GenerationError("spanning triangles need exactly two blocks")
    idx_a = np.flatnonzero(blocks == labels[0])
    idx_b = np.flatnonzero(blocks == labels[1])
    sa, sb = int(stubs[idx_a].sum()), int(stubs[idx_b].sum())
    if (2 * sa - sb) % 3 or (2 * sb - sa) % 3 or 2 * sa < sb or 2 * sb < sa:
        raise GenerationError(f"spanning stubs {sa}, {sb} cannot form AAB and ABB triangles")
    x = (2 * sa - sb) // 3
    a = rng.permutation(np.repeat(idx_a, stubs[idx_a]))
    b = rng.permutation(np.repeat(idx_b, stubs[idx_b]))
    aab = np.column_stack([a[: 2 * x].reshape(-1, 2), b[:x]])
    abb = np.column_stack([a[2 * x :], b[x:].reshape(-1, 2)])
    return np.concatenate([aab.reshape(-1, 3), abb.reshape(-1, 3)])


def _match(stub_counts: np.ndarray, group: int, rng: np.random.Generator) -> np.ndarray:
    stubs = np.repeat(np.arange(len(stub_counts)), stub_counts)
    if len(stubs) % group:
        raise GenerationError(f"stub count {len(stubs)} not divisible by {group}")
    return rng.permutation(stubs).reshape(-1, group)


def higher_order_sbm(
    blocks1: np.ndarray,
    k1: int | np.ndarray = 10,
    k1_in: int | np.ndarray = 9,
    k2: int | np.ndarray = 6,
    alpha_block: float = 0.0,
    blocks2: np.ndarray | None = None,
    seed: int | np.random.SeedSequence | None = None,
    span: float = 0.0,
) -> HigherOrderSBM:
    """Generate a two-block structure with exact per-node degrees.

    Pairwise layer: node i has exactly k1_in[i] edges from a matching inside its
    ``blocks1`` block and k1[i] - k1_in[i] edges from a global random matching.
    Triadic layer: node i has exactly k2[i] triangles, floor or ceil of
    alpha_block * k2[i] of them from a matching inside its ``blocks2`` block and
    the rest from a global random matching. Defects are repaired by switches.

    Disassortative mode: with span > 0, floor or ceil of span times each node's
    non-in-block stubs are matched into triangles that span both ``blocks2``
    blocks (two nodes from one block, one from the other); the rest stay in the
    uniform global matching. span = 0 reproduces the default ensemble exactly.
    """
    blocks1 = np.asarray(blocks1, dtype=np.int64)
    n = len(blocks1)
    blocks2 = blocks1.copy() if blocks2 is None else np.asarray(blocks2, dtype=np.int64)
    if len(blocks2) != n:
        raise ValueError("blocks1 and blocks2 must have the same length")
    if not 0.0 <= alpha_block < 1.0:
        raise ValueError("alpha_block must be in [0, 1); alpha_block = 1 disconnects the layer")
    k1_arr = np.broadcast_to(np.asarray(k1, dtype=np.int64), (n,)).copy()
    k1_in_arr = np.broadcast_to(np.asarray(k1_in, dtype=np.int64), (n,)).copy()
    k2_arr = np.broadcast_to(np.asarray(k2, dtype=np.int64), (n,)).copy()
    if np.any(k1_in_arr > k1_arr) or np.any(k1_in_arr < 0):
        raise ValueError("need 0 <= k1_in <= k1 per node")

    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rng = np.random.default_rng(ss)

    edge_pools = []
    for b in np.unique(blocks1):
        idx = np.flatnonzero(blocks1 == b)
        local = _match(k1_in_arr[idx], 2, rng)
        edge_pools.append(idx[local])
    edge_pools.append(_match(k1_arr - k1_in_arr, 2, rng))
    max_tries = 200 * (int(k1_arr.sum()) + int(k2_arr.sum())) + 10_000
    _repair_pairs(edge_pools, rng, max_tries)

    if not 0.0 <= span <= 1.0:
        raise ValueError("span must be in [0, 1]")
    m_in = split_in_block(k2_arr, alpha_block, blocks2, 3, rng)
    tri_pools = []
    for b in np.unique(blocks2):
        idx = np.flatnonzero(blocks2 == b)
        local = _match(m_in[idx], 3, rng)
        tri_pools.append(idx[local])
    n_in_pools = len(tri_pools)
    m_span = np.zeros(n, dtype=np.int64)
    if span > 0:
        m_span = split_in_block(k2_arr - m_in, span, blocks2, 3, rng)
    tri_pools.append(_match(k2_arr - m_in - m_span, 3, rng))
    preserve: frozenset = frozenset()
    if span > 0:
        tri_pools.append(_spanning_triangles(m_span, blocks2, rng))
        preserve = frozenset({len(tri_pools) - 1})
    _repair_triangles(tri_pools, rng, max_tries, blocks2, preserve)

    edges = np.concatenate([p.reshape(-1, 2) for p in edge_pools]).astype(np.int64)
    edge_in = np.concatenate(
        [np.full(len(p), i < len(edge_pools) - 1) for i, p in enumerate(edge_pools)]
    )
    triangles = np.concatenate([p.reshape(-1, 3) for p in tri_pools]).astype(np.int64)
    tri_in = np.concatenate([np.full(len(p), i < n_in_pools) for i, p in enumerate(tri_pools)])
    tri_span = np.concatenate(
        [np.full(len(p), span > 0 and i == len(tri_pools) - 1) for i, p in enumerate(tri_pools)]
    )

    h = HigherOrderSBM(
        n_nodes=n,
        edges=edges,
        triangles=triangles,
        edge_in_block=edge_in.astype(bool),
        tri_in_block=tri_in.astype(bool),
        blocks1=blocks1,
        blocks2=blocks2,
        alpha_block=float(alpha_block),
        seed=None if isinstance(seed, np.random.SeedSequence) else seed,
        params={
            "k1": k1_arr,
            "k1_in": k1_in_arr,
            "k2": k2_arr,
            "k2_in": m_in,
            "k2_span": m_span,
            "span": float(span),
        },
        tri_spanning=tri_span.astype(bool),
    )
    verify(h)
    return h


def verify(h: HigherOrderSBM) -> None:
    """Check exact degrees, simplicity and realized alignment; raise on any mismatch."""
    p = h.params
    if not np.array_equal(h.k1(), p["k1"]):
        raise GenerationError("pairwise degrees differ from the requested sequence")
    if not np.array_equal(h.k1_in(), p["k1_in"]):
        raise GenerationError("in-block pairwise degrees differ from the requested sequence")
    if not np.array_equal(h.k2(), p["k2"]):
        raise GenerationError("triadic degrees differ from the requested sequence")
    if not np.array_equal(h.k2_in(), p["k2_in"]):
        raise GenerationError("in-block triadic degrees differ from the requested split")

    e = np.sort(h.edges, axis=1)
    if np.any(e[:, 0] == e[:, 1]):
        raise GenerationError("self-loop in pairwise layer")
    if len(np.unique(e, axis=0)) != len(e):
        raise GenerationError("duplicate pairwise edge")
    b1 = h.blocks1[h.edges[h.edge_in_block]]
    if np.any(b1[:, 0] != b1[:, 1]):
        raise GenerationError("in-block pairwise edge crosses blocks")

    t = np.sort(h.triangles, axis=1)
    if np.any((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2])):
        raise GenerationError("degenerate triangle")
    if len(np.unique(t, axis=0)) != len(t):
        raise GenerationError("duplicate triangle")
    b2 = h.blocks2[h.triangles[h.tri_in_block]]
    if np.any((b2[:, 0] != b2[:, 1]) | (b2[:, 1] != b2[:, 2])):
        raise GenerationError("in-block triangle crosses blocks")

    if h.tri_spanning is not None and h.tri_spanning.any():
        bs = h.blocks2[h.triangles[h.tri_spanning]]
        if np.any((bs[:, 0] == bs[:, 1]) & (bs[:, 1] == bs[:, 2])):
            raise GenerationError("spanning triangle lies inside one block")
        if not np.array_equal(
            np.bincount(h.triangles[h.tri_spanning].ravel(), minlength=h.n_nodes),
            p["k2_span"],
        ):
            raise GenerationError("spanning triadic degrees differ from the requested split")

    n_blocks = len(np.unique(h.blocks2))
    tol = 1.5 * n_blocks / p["k2"].sum() + 1e-12
    expected = float(np.sum(h.alpha_block * p["k2"]) / p["k2"].sum())
    if abs(h.realized_alpha_block() - expected) > tol:
        raise GenerationError(
            f"realized alpha_block {h.realized_alpha_block():.6f} differs from "
            f"requested {h.alpha_block:.6f} beyond tolerance {tol:.2e}"
        )


def downward_closed_fraction(h: HigherOrderSBM) -> float:
    """Fraction of triangles whose three pairwise faces are all present as edges."""
    edge_set = {_pair_key(int(a), int(b)) for a, b in h.edges}
    closed = 0
    for a, b, c in h.triangles:
        a, b, c = int(a), int(b), int(c)
        if (
            _pair_key(a, b) in edge_set
            and _pair_key(a, c) in edge_set
            and _pair_key(b, c) in edge_set
        ):
            closed += 1
    return closed / len(h.triangles)


def cross_order_degree_correlation(h: HigherOrderSBM) -> float:
    """Pearson correlation of k1_i and k2_i; NaN when either sequence is constant."""
    a = h.k1().astype(float)
    b = h.k2().astype(float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
