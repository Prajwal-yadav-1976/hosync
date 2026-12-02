"""Single r-uniform layer with exact degrees and planted blocks (any number of blocks).

Every node lies in exactly k hyperedges of size r. A fraction alpha of each node's
hyperedges (floor or ceil of alpha k, with every block total divisible by r) come
from a matching inside its block; the rest come from one global matching. Repeated
nodes inside a hyperedge and duplicate hyperedges are removed by switches that
keep every count exact. For r = 3 and two blocks this is the triadic layer of
hosync.structures.sbm.higher_order_sbm.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from hosync.structures.sbm import GenerationError, _match, split_in_block


def _key(e) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in e))


def repair_uniform(pools: list[np.ndarray], rng: np.random.Generator, max_tries: int) -> None:
    """Remove degenerate and duplicate r-tuples in place by degree-preserving switches."""
    r = pools[0].shape[1]
    count: Counter = Counter()
    for pool in pools:
        for e in pool:
            count[_key(e)] += 1
    seen: set = set()
    bad = []
    for p, pool in enumerate(pools):
        for i, e in enumerate(pool):
            key = _key(e)
            if len(set(key)) < r or key in seen:
                bad.append((p, i))
            seen.add(key)
    tries = 0
    while bad:
        p, i = bad.pop()
        pool = pools[p]
        key_i = _key(pool[i])
        if len(set(key_i)) == r and count[key_i] == 1:
            continue
        fixed = False
        while not fixed:
            tries += 1
            if tries > max_tries:
                raise GenerationError("uniform repair did not converge")
            if len(pool) < 2:
                raise GenerationError("pool too small to repair")
            j = int(rng.integers(len(pool)))
            if j == i:
                continue
            e1, e2 = pool[i].copy(), pool[j].copy()
            distinct_before = len(set(e1.tolist()))
            if distinct_before < r:
                vals, cnt = np.unique(e1, return_counts=True)
                x = int(rng.choice(np.flatnonzero(e1 == vals[cnt > 1][0])))
            else:
                x = int(rng.integers(r))
            y = int(rng.integers(r))
            e1[x], e2[y] = e2[y], e1[x]
            k1n, k2n = _key(e1), _key(e2)
            focal_valid = len(set(k1n)) == r
            if len(set(k2n)) < r or k1n == k2n:
                continue
            if not focal_valid and len(set(k1n)) <= distinct_before:
                continue
            k1o, k2o = _key(pool[i]), _key(pool[j])
            count[k1o] -= 1
            count[k2o] -= 1
            if count[k2n] > 0 or (focal_valid and count[k1n] > 0):
                count[k1o] += 1
                count[k2o] += 1
                continue
            count[k1n] += 1
            count[k2n] += 1
            pool[i], pool[j] = e1, e2
            fixed = focal_valid


def uniform_layer(
    blocks: np.ndarray,
    k: int,
    alpha: float,
    r: int,
    seed: int | np.random.SeedSequence | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """r-uniform hyperedges (rows) and the in-block count m_i of every node."""
    blocks = np.asarray(blocks, dtype=np.int64)
    n = len(blocks)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rng = np.random.default_rng(ss)
    k_arr = np.full(n, int(k), dtype=np.int64)
    m = split_in_block(k_arr, alpha, blocks, r, rng)
    pools = []
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        pools.append(idx[_match(m[idx], r, rng)])
    pools.append(_match(k_arr - m, r, rng))
    repair_uniform(pools, rng, 200 * int(k_arr.sum()) + 10_000)
    he = np.concatenate([p.reshape(-1, r) for p in pools]).astype(np.int64)
    deg = np.bincount(he.ravel(), minlength=n)
    if not np.all(deg == k):
        raise GenerationError("degrees not exact after repair")
    if len({_key(e) for e in he}) != len(he) or any(len(set(e)) < r for e in he.tolist()):
        raise GenerationError("duplicate or degenerate hyperedge after repair")
    return he, m
