"""Empirical hypergraphs: loaders and the two-layer spectral analysis.

Two input formats are supported:

- Benson's labelled format, as read by Nakajima et al. (Zenodo 17713331,
  hypergraph.py): ``hyperedges-<name>.txt`` with one comma-separated hyperedge
  of 1-indexed node ids per line, and ``node-labels-<name>.txt`` with the
  1-indexed class of node i on line i.
- XGI HIF JSON (``incidences`` list of {"edge", "node"} records) or the older
  XGI JSON (``edge-dict``), which carry no class labels for contact-high-school.
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from hosync.observables.spectral import (
    PRIMARY,
    S_GRID,
    VARIANTS,
    centered_indicator_basis,
    lowest_eigs,
    mixture_curves,
    pairwise_laplacian,
    span_fraction,
    sym_observables,
    triadic_laplacian,
)


@dataclass
class TwoLayer:
    """Pairwise and triadic layers on a common node set, relabelled 0..n-1."""

    node_ids: np.ndarray
    edges: np.ndarray
    edge_weights: np.ndarray
    triangles: np.ndarray
    triangle_weights: np.ndarray
    labels: np.ndarray | None

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.node_ids)


def load_benson_labeled(directory: str | Path, name: str) -> tuple[Counter, np.ndarray]:
    """Hyperedge multiset (0-indexed tuples) and 0-indexed class labels."""
    directory = Path(directory)
    counts: Counter = Counter()
    with (directory / f"hyperedges-{name}.txt").open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = tuple(sorted({int(v) - 1 for v in line.split(",")}))
            if len(e) >= 2:
                counts[e] += 1
    with (directory / f"node-labels-{name}.txt").open() as f:
        labels = np.array([int(x) - 1 for x in f.read().split()], dtype=np.int64)
    return counts, labels


def load_xgi_json(path: str | Path) -> Counter:
    """Hyperedge multiset from an XGI HIF or legacy XGI JSON file, keeping raw node ids."""
    with Path(path).open() as f:
        d = json.load(f)
    members: dict[str, set] = {}
    if "incidences" in d:
        for rec in d["incidences"]:
            members.setdefault(str(rec["edge"]), set()).add(int(rec["node"]))
    elif "edge-dict" in d:
        for k, nodes in d["edge-dict"].items():
            members[str(k)] = {int(v) for v in nodes}
    else:
        raise ValueError("unrecognized XGI JSON layout")
    counts: Counter = Counter()
    for nodes in members.values():
        e = tuple(sorted(nodes))
        if len(e) >= 2:
            counts[e] += 1
    return counts


LABEL_KEYS = (
    "classname",
    "class",
    "label",
    "role",
    "status",
    "department",
    "dept",
    "group",
    "category",
)
MISSING_LABEL = "<missing>"


def counts_from_xgi(hypergraph) -> tuple[Counter, list]:
    """Hyperedge multiset of an XGI hypergraph, nodes relabelled 0..n-1 in iteration order.

    Returns the multiset of sorted node tuples (size >= 2) and the original node
    ids in the order used for relabelling.
    """
    order = list(hypergraph.nodes)
    pos = {v: i for i, v in enumerate(order)}
    counts: Counter = Counter()
    for e in hypergraph.edges:
        t = tuple(sorted({pos[v] for v in hypergraph.edges.members(e)}))
        if len(t) >= 2:
            counts[t] += 1
    return counts, order


def guess_label_attribute(hypergraph, max_classes: int = 60) -> str | None:
    """Name of a categorical node attribute usable as class labels, or None.

    Known keys (LABEL_KEYS) are preferred. Otherwise any attribute other than
    "name" with 2 to max_classes distinct values covering at least half the nodes.
    """
    nodes = list(hypergraph.nodes)
    if not nodes:
        return None
    values: dict[str, list] = {}
    for v in nodes:
        attrs = hypergraph.nodes.attrs[v]
        if not isinstance(attrs, dict):
            continue
        for k, x in attrs.items():
            if isinstance(x, str | int | bool):
                values.setdefault(k, []).append(x)

    def usable(k: str) -> bool:
        vals = values.get(k, [])
        return len(vals) >= 0.5 * len(nodes) and 2 <= len(set(vals)) <= max_classes

    for k in LABEL_KEYS:
        if usable(k):
            return k
    for k in sorted(values):
        if k != "name" and usable(k):
            return k
    return None


def node_attribute_labels(hypergraph, order: list, key: str) -> tuple[np.ndarray, int]:
    """Integer class labels from a node attribute, in ``order``.

    Nodes without the attribute form one extra class MISSING_LABEL. Returns the
    labels and the number of nodes without the attribute.
    """
    raw = []
    for v in order:
        attrs = hypergraph.nodes.attrs[v]
        x = attrs.get(key) if isinstance(attrs, dict) else None
        raw.append(MISSING_LABEL if x is None else str(x))
    classes = {c: i for i, c in enumerate(sorted(set(raw)))}
    labels = np.array([classes[c] for c in raw], dtype=np.int64)
    return labels, sum(c == MISSING_LABEL for c in raw)


PERIPHERAL_PN = 10.0
PERIPHERAL_DEG_MASS = 0.5
SYM_LAM1_RATIO_MAX = 0.1
XGI_CACHE = Path("data/xgi_cache")


def load_xgi_cached(
    name: str, cache_dir: Path | str = XGI_CACHE, attempts: int = 5, wait: float = 2.0
):
    """xgi.load_xgi_data with retries and a local pickle cache (data/ is gitignored).

    The first successful download is pickled to cache_dir/name.pkl and every
    later call reads that file, so flaky connections only matter once.
    """
    import xgi

    path = Path(cache_dir) / f"{name}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    last = None
    for k in range(attempts):
        try:
            h = xgi.load_xgi_data(name)
        except Exception as exc:
            last = exc
            if k < attempts - 1:
                time.sleep(wait * 2**k)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(h, f)
        return h
    raise RuntimeError(f"could not load {name} after {attempts} attempts: {last}") from last


def sym_reliable(lam1_over_lam2: float) -> bool:
    """Screening rule for L_sym results: max_s lambda1 / lambda2 below SYM_LAM1_RATIO_MAX."""
    return bool(np.isfinite(lam1_over_lam2) and lam1_over_lam2 < SYM_LAM1_RATIO_MAX)


def alignment_label(sin2: float) -> str:
    """ "aligned" below sin^2 = 0.1, "misaligned" above 0.3, "partial" between."""
    if sin2 < 0.1:
        return "aligned"
    if sin2 > 0.3:
        return "misaligned"
    return "partial"


def screen_flag(
    sin2: float, pn_a: float, pn_b: float, deg_mass_a: float = 1.0, deg_mass_b: float = 1.0
) -> str:
    """Screening label for the Fiedler pair of A and B. Heuristic, not a test.

    pn is the participation number 1 / sum(v^4) in nodes; deg_mass is
    sum(v_i^2 k_i) / mean(k), below 1 when the mode sits on low-degree nodes.
    "peripheral" if either mode has pn < PERIPHERAL_PN or deg_mass <
    PERIPHERAL_DEG_MASS: the stability-limiting mode is then set by a few weakly
    attached nodes, not by communities. Otherwise alignment_label(sin2).
    """
    if min(pn_a, pn_b) < PERIPHERAL_PN or min(deg_mass_a, deg_mass_b) < PERIPHERAL_DEG_MASS:
        return "peripheral"
    return alignment_label(sin2)


def _orthonormal(v: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(v)
    return q


def subspace_sin2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """sin^2 of the principal angles between the column spans of u and v."""
    cos = np.linalg.svd(_orthonormal(u).T @ _orthonormal(v), compute_uv=False)
    return 1.0 - np.clip(cos, 0.0, 1.0) ** 2


def degree_corrected_modes(lap: sp.spmatrix, deg: np.ndarray, k: int) -> np.ndarray:
    """k lowest nontrivial random-walk eigenvectors of a Laplacian, unit norm.

    Solves the normalized problem D^-1/2 L D^-1/2 x = lambda x and returns
    D^-1/2 x. Degree correction removes the pull of low-degree nodes, so these
    modes follow mesoscale structure (communities) rather than the periphery.
    """
    d = np.asarray(deg, dtype=float)
    dinv = sp.diags(1.0 / np.sqrt(d))
    _, x = lowest_eigs(dinv @ lap @ dinv, k + 1, vectors=True)
    y = dinv @ x[:, 1:]
    return y / np.linalg.norm(y, axis=0)


def _components_mask(n: int, pairs: np.ndarray) -> np.ndarray:
    """Boolean mask of the largest connected component of a graph given by pairs."""
    if len(pairs) == 0:
        return np.zeros(n, dtype=bool)
    adj = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(adj, directed=False)
    return comp == np.bincount(comp).argmax()


def build_two_layer(
    counts: Counter,
    labels: np.ndarray | None = None,
    weighted: bool = False,
    min_k2: int = 1,
) -> TwoLayer:
    """L1 from size-2 and L2 from size-3 hyperedges on nodes present in both.

    The node set is reduced until it is the intersection of the largest
    connected component of each layer, so both layers are connected on it,
    and (if ``min_k2`` > 1) every node lies in at least ``min_k2`` triangles.
    Hyperedges of size 4 or more are ignored. Unweighted unless ``weighted``,
    in which case each hyperedge counts with its multiplicity.
    """
    pairs = {e: c for e, c in counts.items() if len(e) == 2}
    tris = {e: c for e, c in counts.items() if len(e) == 3}
    keep = {v for e in pairs for v in e} & {v for e in tris for v in e}
    if not keep:
        raise ValueError(
            f"no node lies in both a size-2 and a size-3 hyperedge "
            f"({len(pairs)} size-2, {len(tris)} size-3)"
        )
    while True:
        p_list = [e for e in pairs if e[0] in keep and e[1] in keep]
        t_list = [e for e in tris if all(v in keep for v in e)]
        ids = np.array(sorted(keep), dtype=np.int64)
        pos = {v: i for i, v in enumerate(ids)}
        n = len(ids)
        pe = np.array([[pos[a], pos[b]] for a, b in p_list], dtype=np.int64).reshape(-1, 2)
        te = np.array([[pos[v] for v in t] for t in t_list], dtype=np.int64).reshape(-1, 3)
        tri_pairs = np.concatenate([te[:, [0, 1]], te[:, [0, 2]], te[:, [1, 2]]])
        mask = _components_mask(n, pe) & _components_mask(n, tri_pairs)
        present = np.zeros(n, dtype=bool)
        present[pe.ravel()] = True
        both = np.bincount(te.ravel(), minlength=n) >= max(1, min_k2)
        mask &= present & both
        if mask.all():
            break
        keep = set(ids[mask].tolist())
        if not keep:
            raise ValueError("no common connected node set")
    ew = np.array([pairs[e] if weighted else 1 for e in p_list], dtype=float)
    tw = np.array([tris[e] if weighted else 1 for e in t_list], dtype=float)
    lab = None if labels is None else np.asarray(labels)[ids]
    return TwoLayer(ids, pe, ew, te, tw, lab)


def two_layer_observables(tl: TwoLayer, s_grid=S_GRID, variants=VARIANTS, k_sub: int = 4) -> dict:
    """Spectral observables of an empirical two-layer structure (norm mean and diag).

    Besides R and zeta, records the localization of the two Fiedler vectors
    (participation number, degree mass) and the mesoscale alignment of the two
    orders: sin^2 of the principal angles between the k_sub lowest
    degree-corrected modes of each layer. The smallest angle decides
    mesoscale_flag: if even the best-matched pair of low modes differs, the
    two orders share no community direction among their k_sub slowest modes.
    Unmatched modes beyond the number of communities are bulk noise, so the
    mean angle is reported but not used for the flag. With labels,
    class_span_dc_* is the mean cos^2 of the principal angles between the
    centered class-indicator space and each layer's degree-corrected modes.
    """
    n = tl.n_nodes
    l1 = pairwise_laplacian(tl.edges, n, tl.edge_weights)
    l2 = triadic_laplacian(tl.triangles, n, tl.triangle_weights)
    k1 = np.asarray(l1.diagonal())
    k2 = np.asarray(l2.diagonal()) / 2.0
    k1_bar, k2_bar = float(k1.mean()), float(k2.mean())
    a, b = l1 / k1_bar, l2 / k2_bar
    wa, va = lowest_eigs(a, 3, vectors=True)
    wb, vb = lowest_eigs(b, 3, vectors=True)
    curves = mixture_curves(a, b, k1_bar, k2_bar, s_grid, variants)
    s_arr = np.asarray(s_grid, dtype=float)
    half = int(np.argmin(np.abs(s_arr - 0.5)))
    out = {
        "n_nodes": n,
        "n_edges": len(tl.edges),
        "n_triangles": len(tl.triangles),
        "k1_mean": float(np.mean(np.bincount(tl.edges.ravel(), minlength=n))),
        "k2_mean": float(np.mean(np.bincount(tl.triangles.ravel(), minlength=n))),
        "k1_weighted_mean": k1_bar,
        "k2_weighted_mean": k2_bar,
        "k2_min": int(np.bincount(tl.triangles.ravel(), minlength=n).min()),
        "lam2_A": wa[1],
        "lam3_A": wa[2],
        "lam2_B": wb[1],
        "lam3_B": wb[2],
        "ov_A_B": abs(float(va[:, 1] @ vb[:, 1])),
        "sin2_A_B": 1.0 - float(va[:, 1] @ vb[:, 1]) ** 2,
        "ipr_v2_A": float(np.sum(va[:, 1] ** 4)),
        "ipr_v2_B": float(np.sum(vb[:, 1] ** 4)),
        "ipr_uniform": 1.0 / n,
        "pn_v2_A": float(1.0 / np.sum(va[:, 1] ** 4)),
        "pn_v2_B": float(1.0 / np.sum(vb[:, 1] ** 4)),
        "deg_mass_v2_A": float(va[:, 1] ** 2 @ k1 / k1_bar),
        "deg_mass_v2_B": float(vb[:, 1] ** 2 @ k2 / k2_bar),
    }
    out["flag"] = screen_flag(
        out["sin2_A_B"],
        out["pn_v2_A"],
        out["pn_v2_B"],
        out["deg_mass_v2_A"],
        out["deg_mass_v2_B"],
    )
    sym = sym_observables(l1, l2, s_grid)
    sym.pop("_rw_v2_A")
    sym.pop("_rw_v2_B")
    out.update(sym)
    out["sym_reliable"] = sym_reliable(sym["lam1_over_lam2_max_sumB_sym"])
    out["rw_flag"] = screen_flag(
        sym["rw_sin2_A_B"],
        sym["rw_pn_v2_A"],
        sym["rw_pn_v2_B"],
        sym["rw_deg_mass_v2_A"],
        sym["rw_deg_mass_v2_B"],
    )
    k_sub = int(min(k_sub, n - 2))
    ma = degree_corrected_modes(l1, k1, k_sub)
    mb = degree_corrected_modes(l2, 2.0 * k2, k_sub)
    sub = subspace_sin2(ma, mb)
    out["k_sub"] = k_sub
    out["dc_sin2_fiedler"] = float(1.0 - (ma[:, 0] @ mb[:, 0]) ** 2)
    out["dc_sin2_sub_min"] = float(sub.min())
    out["dc_sin2_sub_mean"] = float(sub.mean())
    out["dc_sin2_angles"] = " ".join(f"{x:.3f}" for x in np.sort(sub))
    out["dc_n_shared"] = int(np.sum(sub < 0.1))
    out["mesoscale_flag"] = alignment_label(out["dc_sin2_sub_min"])
    for var in variants:
        r, z = curves[var]
        out[f"R_max_{var}"] = float(r.max())
        out[f"R_argmax_s_{var}"] = float(s_arr[int(r.argmax())])
        out[f"R_s05_{var}"] = float(r[half])
        out[f"zeta_max_{var}"] = float(z.max())
        out[f"zeta_s05_{var}"] = float(z[half])
        if var == PRIMARY:
            for s, rv, zv in zip(s_arr, r, z, strict=True):
                out[f"R_s{s:.2f}"] = float(rv)
                out[f"zeta_s{s:.2f}"] = float(zv)
    if tl.labels is not None:
        q = centered_indicator_basis(tl.labels)
        out["n_classes"] = int(len(np.unique(tl.labels)))
        out["class_span_v2_A"] = span_fraction(va[:, 1], q)
        out["class_span_v2_B"] = span_fraction(vb[:, 1], q)
        w, v = lowest_eigs(0.5 * a + 0.5 * b, 2, vectors=True)
        out["class_span_v2_L05"] = span_fraction(v[:, 1], q)
        out["class_span_dc_A"] = float(1.0 - subspace_sin2(q, ma).mean())
        out["class_span_dc_B"] = float(1.0 - subspace_sin2(q, mb).mean())
    return out


def permute_triadic(tl: TwoLayer, perm: np.ndarray) -> TwoLayer:
    """Relabel the triadic layer by perm (node i takes the triangles of perm[i]).

    Each layer keeps its own structure exactly; only the correspondence between
    the two orders' nodes changes.
    """
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    return TwoLayer(
        node_ids=tl.node_ids,
        edges=tl.edges,
        edge_weights=tl.edge_weights,
        triangles=inv[tl.triangles],
        triangle_weights=tl.triangle_weights,
        labels=tl.labels,
    )


def degree_binned_permutation(
    deg: np.ndarray, bin_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Permutation that only exchanges nodes within consecutive bins of the degree ranking."""
    order = np.lexsort((rng.random(len(deg)), deg))
    perm = np.arange(len(deg))
    for start in range(0, len(deg), bin_size):
        block = order[start : start + bin_size]
        perm[block] = rng.permutation(block)
    return perm
