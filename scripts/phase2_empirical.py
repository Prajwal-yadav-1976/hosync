"""Phase 2 of the final push: new datasets and weighted nulls (run where the XGI data load).

Follows docs/phase2/PREREGISTRATION.md, written before any of the new datasets was
loaded. Outputs in docs/phase2:

scan_new.csv        : the four new datasets, four settings each, the observables of
                      scripts/empirical_screen.py (exact suprema under mean, diag
                      and N(s), screens on both layer normalizations)
nulls_new.csv       : unweighted k2 >= 3 core of each new dataset, degree-preserving
                      rewiring of the triadic layer and of both layers, 100 each;
                      samples in which a rewired layer is disconnected are skipped
                      and counted, as in the weighted nulls
weighted_nulls.csv  : the four weighted settings that pass all three operators, the
                      same two rewirings in two weighted variants, 100 each:
                      carry    - unique hyperedges rewired on the unweighted degrees,
                                 the multiset of weights reassigned at random
                      strength - every unit of weight rewired as its own stub, so
                                 each node's strength is kept exactly

    python scripts/phase2_empirical.py
    python scripts/phase2_empirical.py --parts weighted_nulls --samples 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))

import empirical_screen as rev  # noqa: E402
import hosync.observables.exact as ex  # noqa: E402
import realdata_null as rn  # noqa: E402
from hosync.empirical import (  # noqa: E402
    TwoLayer,
    build_two_layer,
    counts_from_xgi,
    load_xgi_cached,
)
from hosync.structures import GenerationError  # noqa: E402
from hosync.structures.sbm import _match, _repair_pairs, _repair_triangles  # noqa: E402

OUT = Path("docs/phase2")
NEW = ("senate-bills", "house-bills", "tags-math-sx", "cs-cocitations")
WEIGHTED = (
    ("science-gallery", 3),
    ("science-gallery", 1),
    ("invs13", 1),
    ("invs15", 3),
)


def connected(n: int, groups: np.ndarray) -> bool:
    """Whether the clique projection of the hyperedges (rows of groups) is connected."""
    r = groups.shape[1]
    rows = np.concatenate([groups[:, i] for i in range(r) for j in range(r) if i != j])
    cols = np.concatenate([groups[:, j] for i in range(r) for j in range(r) if i != j])
    adj = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(adj, directed=False)[0] == 1


def fix_degenerate(groups: np.ndarray, rng: np.random.Generator, max_tries: int) -> None:
    """Swap nodes until no row repeats a node; duplicates rows are allowed (they become weight)."""
    r = groups.shape[1]
    bad = [i for i, g in enumerate(groups) if len(set(g.tolist())) < r]
    tries = 0
    while bad:
        i = bad.pop()
        while len(set(groups[i].tolist())) < r:
            tries += 1
            if tries > max_tries:
                raise GenerationError("degenerate repair did not converge")
            j = int(rng.integers(len(groups)))
            if j == i:
                continue
            vals, cnt = np.unique(groups[i], return_counts=True)
            x = int(rng.choice(np.flatnonzero(groups[i] == vals[cnt > 1][0])))
            y = int(rng.integers(r))
            a, b = groups[i].copy(), groups[j].copy()
            a[x], b[y] = b[y], a[x]
            if len(set(b.tolist())) < r:
                continue
            groups[i], groups[j] = a, b


def aggregate(units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique sorted rows and their multiplicities."""
    rows, counts = np.unique(np.sort(units, axis=1), axis=0, return_counts=True)
    return rows.astype(np.int64), counts.astype(float)


def rewire_weighted(tl: TwoLayer, mode: str, variant: str, rng: np.random.Generator) -> TwoLayer:
    """Degree- or strength-preserving rewiring of the triadic layer (and pairwise if both)."""
    n = tl.n_nodes

    def one(groups: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = groups.shape[1]
        if variant == "carry":
            k = np.bincount(groups.ravel(), minlength=n)
            new = _match(k, r, rng)
            if r == 2:
                _repair_pairs([new], rng, 200 * len(new) + 10_000)
            else:
                _repair_triangles([new], rng, 200 * len(new) + 10_000)
            return np.asarray(new, dtype=np.int64), rng.permutation(weights)
        w = np.rint(weights).astype(np.int64)
        s = np.bincount(np.repeat(groups, w, axis=0).ravel(), minlength=n)
        units = _match(s, r, rng)
        fix_degenerate(units, rng, 200 * len(units) + 10_000)
        return aggregate(units)

    tris, tw = one(tl.triangles, tl.triangle_weights)
    edges, ew = tl.edges, tl.edge_weights
    if mode == "both":
        edges, ew = one(tl.edges, tl.edge_weights)
    return TwoLayer(
        node_ids=tl.node_ids,
        edges=edges,
        edge_weights=ew,
        triangles=tris,
        triangle_weights=tw,
        labels=None,
    )


def nulls_connected(name: str, samples: int) -> pd.DataFrame:
    """rev.nulls without permutations, same seeds; samples with a disconnected layer skipped."""
    counts, _ = counts_from_xgi(load_xgi_cached(name))
    tl = build_two_layer(counts, None, weighted=False, min_k2=3)
    rows = [{"dataset": name, "mode": "observed", "sample": -1, **rev.observe(tl)}]
    for mode in ("triadic", "both"):
        rng = np.random.default_rng([20261109, 3, len(mode), sum(map(ord, name))])
        disconnected = failed = 0
        for i in range(samples):
            try:
                null = rn.rewire(tl, mode, rng)
            except (GenerationError, ValueError, RuntimeError):
                failed += 1
                continue
            if not (
                connected(null.n_nodes, null.edges) and connected(null.n_nodes, null.triangles)
            ):
                disconnected += 1
                continue
            ex.FALLBACKS[0] = 0
            t1 = time.time()
            try:
                obs = rev.observe(null)
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                failed += 1
                continue
            extra = {"solver": ex.SOLVER, "fallbacks": ex.FALLBACKS[0], "seconds": time.time() - t1}
            rows.append({"dataset": name, "mode": mode, "sample": i, **obs, **extra})
            if (i + 1) % 10 == 0:
                print(name, mode, f"{i + 1}/{samples}", f"{extra['seconds']:.0f}s", flush=True)
        print(name, mode, f"disconnected {disconnected}", f"failed {failed}", flush=True)
    return pd.DataFrame(rows)


def weighted_nulls(samples: int) -> pd.DataFrame:
    """Observed and null rows for the four weighted settings."""
    rows = []
    for name, min_k2 in WEIGHTED:
        counts, _ = counts_from_xgi(load_xgi_cached(name))
        tl = build_two_layer(counts, None, weighted=True, min_k2=min_k2)
        base = {"dataset": name, "min_k2": min_k2, "weighted": True}
        rows.append({**base, "mode": "observed", "variant": "-", "sample": -1, **rev.observe(tl)})
        for variant in ("carry", "strength"):
            for mode in ("triadic", "both"):
                rng = np.random.default_rng(
                    [20261129, min_k2, len(mode), len(variant), sum(map(ord, name))]
                )
                skipped = 0
                for i in range(samples):
                    try:
                        null = rewire_weighted(tl, mode, variant, rng)
                        if not (
                            connected(null.n_nodes, null.edges)
                            and connected(null.n_nodes, null.triangles)
                        ):
                            skipped += 1
                            continue
                        obs = rev.observe(null)
                    except (GenerationError, ValueError, np.linalg.LinAlgError, RuntimeError):
                        skipped += 1
                        continue
                    rows.append({**base, "mode": mode, "variant": variant, "sample": i, **obs})
                print(name, min_k2, variant, mode, f"skipped {skipped}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the requested parts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["scan_new", "nulls_new", "weighted_nulls"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=list(NEW))
    ap.add_argument("--solver", choices=["lanczos", "hybrid", "shift_invert"], default="lanczos")
    args = ap.parse_args()
    ex.SOLVER = args.solver
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if "scan_new" in args.parts:
        rev.scan(NEW).to_csv(OUT / "scan_new.csv", index=False, float_format="%.6g")
    if "nulls_new" in args.parts:
        for name in args.datasets:
            path = OUT / f"nulls_new_{name}.csv"
            if path.exists():
                print(name, "already done:", path, flush=True)
                continue
            try:
                d = nulls_connected(name, args.samples)
            except ValueError as exc:
                print(name, "no unweighted k2 >= 3 core:", exc, flush=True)
                continue
            d.to_csv(path, index=False, float_format="%.6g")
            print(name, "saved", path, flush=True)
        parts = [OUT / f"nulls_new_{name}.csv" for name in NEW]
        if all(p.exists() for p in parts):
            pd.concat([pd.read_csv(p) for p in parts]).to_csv(
                OUT / "nulls_new.csv", index=False, float_format="%.6g"
            )
            print("merged", OUT / "nulls_new.csv", flush=True)
    if "weighted_nulls" in args.parts:
        weighted_nulls(args.samples).to_csv(
            OUT / "weighted_nulls.csv", index=False, float_format="%.6g"
        )
    print(f"done in {time.time() - t0:.0f}s; outputs in {OUT}")


if __name__ == "__main__":
    main()
