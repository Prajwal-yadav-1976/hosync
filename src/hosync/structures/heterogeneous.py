"""Heterogeneous per-node degree sequences for the robustness axis (Axis 3).

Every family has a fixed target mean and minimum degree K_MIN, so no node sits
in fewer than three triangles (the k2 >= 3 rule used on real data):

hom      constant degree, the baseline of the main results
uni2     uniform integer in [mean - 2, mean + 2]
poi      K_MIN + Poisson(mean - K_MIN)
nb0.5    K_MIN + gamma-mixed Poisson (negative binomial), gamma CV 0.5
nb1.0    as nb0.5 with gamma CV 1.0 (geometric-like tail)

Pairwise and triadic sequences are drawn independently and then either kept
independent ("indep") or rank-matched ("comono", the most active nodes are the
most active in both orders, as in contact data). Sums are nudged up by single
units to the divisibility the matchings need.
"""

from __future__ import annotations

import numpy as np

from hosync.structures.sbm import split_in_block

K_MIN = 3
SPECS = ("hom", "uni2", "poi", "nb0.5", "nb1.0")
COUPLINGS = ("comono", "indep")


def degree_sequence(n: int, mean: int, spec: str, rng: np.random.Generator) -> np.ndarray:
    """Draw n degrees from one family with the given target mean."""
    if mean < K_MIN:
        raise ValueError(f"mean degree {mean} below K_MIN = {K_MIN}")
    if spec == "hom":
        return np.full(n, mean, dtype=np.int64)
    if spec == "uni2":
        if mean - 2 < K_MIN:
            raise ValueError("uni2 needs mean >= K_MIN + 2")
        return rng.integers(mean - 2, mean + 3, size=n).astype(np.int64)
    excess = float(mean - K_MIN)
    if spec == "poi":
        return K_MIN + rng.poisson(excess, size=n).astype(np.int64)
    if spec.startswith("nb"):
        cv = float(spec[2:])
        shape = 1.0 / (cv * cv)
        lam = rng.gamma(shape, excess / shape, size=n)
        return K_MIN + rng.poisson(lam).astype(np.int64)
    raise ValueError(f"unknown degree family {spec!r}")


def fix_sum(k: np.ndarray, divisor: int, rng: np.random.Generator) -> np.ndarray:
    """Add 1 to random nodes until the total is divisible by ``divisor``."""
    k = k.copy()
    while k.sum() % divisor:
        k[int(rng.integers(len(k)))] += 1
    return k


def rank_match(lead: np.ndarray, follow: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reorder ``follow`` so its ranks match those of ``lead`` (ties broken at random)."""
    order = np.lexsort((rng.random(len(lead)), lead))
    out = np.empty_like(follow)
    out[order] = np.sort(follow)
    return out


def heterogeneous_degrees(
    blocks: np.ndarray,
    k1_mean: int,
    k2_mean: int,
    spec: str,
    coupling: str,
    pair_in_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node k1, k1_in and k2 ready for higher_order_sbm.

    k1_in is floor or ceil of pair_in_fraction * k1 per node with even block totals.
    """
    n = len(blocks)
    k1 = degree_sequence(n, k1_mean, spec, rng)
    k2 = degree_sequence(n, k2_mean, spec, rng)
    if coupling == "comono":
        k2 = rank_match(k1, k2, rng)
    elif coupling != "indep":
        raise ValueError(f"unknown coupling {coupling!r}")
    k1 = fix_sum(k1, 2, rng)
    k2 = fix_sum(k2, 3, rng)
    k1_in = split_in_block(k1, pair_in_fraction, blocks, 2, rng)
    return k1, k1_in, k2


def degree_stats(k: np.ndarray, prefix: str) -> dict:
    """Mean, CV, min, max and size-biased mean kappa = <k^2>/<k> of a degree sequence."""
    k = np.asarray(k, dtype=float)
    return {
        f"{prefix}_mean": float(k.mean()),
        f"{prefix}_cv": float(k.std() / k.mean()),
        f"{prefix}_min": int(k.min()),
        f"{prefix}_max": int(k.max()),
        f"{prefix}_kappa": float(np.sum(k * k) / k.sum()),
    }
