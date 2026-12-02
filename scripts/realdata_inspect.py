"""What the slow modes of a real two-layer core correspond to.

For one dataset and core (default science-gallery, k2 >= 3, unweighted):

- 2 x 2 sign contingency table of v2(A) against v2(B) (norm mean Fiedler
  vectors), and the same for the random-walk Fiedler vectors;
- modularity of each sign split in the pairwise graph and in the triadic
  projection (weights = shared triangles);
- connected components of each layer;
- Louvain communities of each layer, their NMI, and how the sign groups sit
  across them;
- if hyperedges carry a time-like attribute, each node's median hyperedge time,
  summarized per sign group and per Louvain community (temporal structure);
- node attribute keys, and the participation number of each Fiedler vector.

Writes docs/realdata_inspect/<dataset>_k2ge<min_k2>.json and prints a report.

    python scripts/realdata_inspect.py
    python scripts/realdata_inspect.py --dataset contact-high-school
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from networkx.algorithms.community import louvain_communities, modularity

from hosync.empirical import (
    TwoLayer,
    build_two_layer,
    counts_from_xgi,
    degree_corrected_modes,
    load_xgi_cached,
)
from hosync.observables import lowest_eigs
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian

TIME_KEYS = ("timestamp", "time", "t", "times", "start", "day", "date")


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized mutual information (arithmetic mean normalization)."""
    n = len(a)
    ca, cb, cab = (
        Counter(a.tolist()),
        Counter(b.tolist()),
        Counter(zip(a.tolist(), b.tolist(), strict=True)),
    )
    ha = -sum(c / n * np.log(c / n) for c in ca.values())
    hb = -sum(c / n * np.log(c / n) for c in cb.values())
    mi = sum(c / n * np.log(c * n / (ca[x] * cb[y])) for (x, y), c in cab.items())
    return float(2 * mi / (ha + hb)) if ha + hb > 0 else 1.0


def layer_graphs(tl: TwoLayer) -> tuple[nx.Graph, nx.Graph]:
    """Pairwise graph and weighted triadic projection on nodes 0..n-1."""
    g1, g2 = nx.Graph(), nx.Graph()
    g1.add_nodes_from(range(tl.n_nodes))
    g2.add_nodes_from(range(tl.n_nodes))
    for (i, j), w in zip(tl.edges.tolist(), tl.edge_weights.tolist(), strict=True):
        g1.add_edge(i, j, weight=w)
    for tri, w in zip(tl.triangles.tolist(), tl.triangle_weights.tolist(), strict=True):
        for x in range(3):
            for y in range(x + 1, 3):
                u, v = tri[x], tri[y]
                old = g2[u][v]["weight"] if g2.has_edge(u, v) else 0.0
                g2.add_edge(u, v, weight=old + w)
    return g1, g2


def sign_table(va: np.ndarray, vb: np.ndarray) -> dict:
    """Counts of (sign v2(A), sign v2(B)) with B's sign fixed to agree on the larger diagonal."""
    sa, sb = va >= 0, vb >= 0
    if np.sum(sa == sb) < np.sum(sa != sb):
        sb = ~sb
    return {
        "A+B+": int(np.sum(sa & sb)),
        "A+B-": int(np.sum(sa & ~sb)),
        "A-B+": int(np.sum(~sa & sb)),
        "A-B-": int(np.sum(~sa & ~sb)),
        "agree_fraction": float(np.mean(sa == sb)),
    }


def minority_overlap(va: np.ndarray, vb: np.ndarray, lab: np.ndarray) -> dict:
    """How the smaller sign side of each Fiedler vector spreads over communities.

    For each vector: the size of its smaller side, the number of community
    members it contains per community (largest first), and the community sizes,
    so an exact match to one community or a union of a few shows directly.
    """
    sizes = np.bincount(lab)
    out = {}
    for name, v in (("v2_A", va), ("v2_B", vb)):
        side = v >= 0 if np.sum(v >= 0) <= np.sum(v < 0) else v < 0
        hits = np.bincount(lab[side], minlength=len(sizes))
        order = np.argsort(hits)[::-1]
        out[name] = {
            "minority_size": int(side.sum()),
            "per_community": [
                {
                    "community": int(c),
                    "members_in_side": int(hits[c]),
                    "community_size": int(sizes[c]),
                }
                for c in order
                if hits[c] > 0
            ],
        }
    a_side = va >= 0 if np.sum(va >= 0) <= np.sum(va < 0) else va < 0
    b_side = vb >= 0 if np.sum(vb >= 0) <= np.sum(vb < 0) else vb < 0
    out["minority_sides_overlap"] = int(np.sum(a_side & b_side))
    return out


def node_times(
    hypergraph, order: list, node_ids: np.ndarray
) -> tuple[str | None, np.ndarray | None]:
    """Median time of each core node's hyperedges, if hyperedges carry a time attribute."""
    attrs = {}
    for e in hypergraph.edges:
        attrs = hypergraph.edges[e]
        if attrs:
            break
    key = next((k for k in TIME_KEYS if k in attrs), None)
    if key is None:
        return None, None
    pos = {order[int(i)]: k for k, i in enumerate(node_ids)}
    times: list[list[float]] = [[] for _ in node_ids]
    for e in hypergraph.edges:
        t = hypergraph.edges[e].get(key)
        try:
            t = float(t)
        except (TypeError, ValueError):
            continue
        for v in hypergraph.edges.members(e):
            if v in pos:
                times[pos[v]].append(t)
    med = np.array([np.median(t) if t else np.nan for t in times])
    return key, med


def group_times(med: np.ndarray, groups: np.ndarray) -> dict:
    """Median and interquartile range of node times per group."""
    out = {}
    for g in sorted(set(groups.tolist())):
        v = med[(groups == g) & np.isfinite(med)]
        if len(v):
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            out[str(g)] = {"n": int(len(v)), "median": float(q2), "q1": float(q1), "q3": float(q3)}
    return out


def inspect(tl: TwoLayer, hypergraph=None, order: list | None = None, seed: int = 1) -> dict:
    """The full report as a dict."""
    n = tl.n_nodes
    l1 = pairwise_laplacian(tl.edges, n, tl.edge_weights)
    l2 = triadic_laplacian(tl.triangles, n, tl.triangle_weights)
    k1, k2 = np.asarray(l1.diagonal()), np.asarray(l2.diagonal()) / 2.0
    _, va = lowest_eigs(l1 / k1.mean(), 2, vectors=True)
    _, vb = lowest_eigs(l2 / k2.mean(), 2, vectors=True)
    va, vb = va[:, 1], vb[:, 1]
    ra = degree_corrected_modes(l1, k1, 1)[:, 0]
    rb = degree_corrected_modes(l2, 2.0 * k2, 1)[:, 0]
    g1, g2 = layer_graphs(tl)
    parts = {}
    for name, v in (("v2_A", va), ("v2_B", vb), ("rw_v2_A", ra), ("rw_v2_B", rb)):
        side = [set(np.flatnonzero(v >= 0).tolist()), set(np.flatnonzero(v < 0).tolist())]
        parts[name] = {
            "sizes": [len(side[0]), len(side[1])],
            "participation_number": float(1.0 / np.sum(v**4)),
            "modularity_in_pairwise": float(modularity(g1, side, weight="weight")),
            "modularity_in_triadic": float(modularity(g2, side, weight="weight")),
        }
    com1 = louvain_communities(g1, weight="weight", seed=seed)
    com2 = louvain_communities(g2, weight="weight", seed=seed)
    lab1, lab2 = np.empty(n, int), np.empty(n, int)
    for k, c in enumerate(sorted(com1, key=len, reverse=True)):
        lab1[list(c)] = k
    for k, c in enumerate(sorted(com2, key=len, reverse=True)):
        lab2[list(c)] = k
    sa, sb = (va >= 0).astype(int), (vb >= 0).astype(int)
    report = {
        "n_nodes": n,
        "n_edges": len(tl.edges),
        "n_triangles": len(tl.triangles),
        "components_pairwise": nx.number_connected_components(g1),
        "components_triadic": nx.number_connected_components(g2),
        "sign_table_mean_norm": sign_table(va, vb),
        "sign_table_random_walk": sign_table(ra, rb),
        "splits": parts,
        "louvain_pairwise": {
            "n_communities": len(com1),
            "sizes": sorted((len(c) for c in com1), reverse=True)[:12],
            "modularity": float(modularity(g1, com1, weight="weight")),
        },
        "louvain_triadic": {
            "n_communities": len(com2),
            "sizes": sorted((len(c) for c in com2), reverse=True)[:12],
            "modularity": float(modularity(g2, com2, weight="weight")),
        },
        "nmi_louvain_pairwise_vs_triadic": nmi(lab1, lab2),
        "nmi_sign_v2A_vs_louvain_pairwise": nmi(sa, lab1),
        "nmi_sign_v2B_vs_louvain_triadic": nmi(sb, lab2),
        "nmi_sign_v2A_vs_sign_v2B": nmi(sa, sb),
        "minority_sides_in_louvain_pairwise": minority_overlap(va, vb, lab1),
        "minority_sides_in_louvain_triadic": minority_overlap(va, vb, lab2),
    }
    if hypergraph is not None and order is not None:
        key, med = node_times(hypergraph, order, tl.node_ids)
        report["time_key"] = key
        report["node_attribute_keys"] = sorted(
            {k for v in list(hypergraph.nodes)[:50] for k in hypergraph.nodes[v]}
        )
        if med is not None:
            report["times_by_sign_v2A"] = group_times(med, sa)
            report["times_by_sign_v2B"] = group_times(med, sb)
            report["times_by_louvain_pairwise"] = group_times(med, lab1)
            report["times_by_louvain_triadic"] = group_times(med, lab2)
    return report


def main() -> None:
    """Load, inspect, write and print."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="science-gallery")
    ap.add_argument("--min-k2", type=int, default=3)
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--out", default="docs/realdata_inspect")
    args = ap.parse_args()
    h = load_xgi_cached(args.dataset)
    counts, order = counts_from_xgi(h)
    tl = build_two_layer(counts, None, weighted=args.weighted, min_k2=args.min_k2)
    report = inspect(tl, h, order)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_k2ge{args.min_k2}{'_weighted' if args.weighted else ''}"
    (out / f"{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
