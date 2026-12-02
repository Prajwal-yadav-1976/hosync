"""Empirical hypergraphs with grid-free maxima and the random-walk mixture N(s).

Needs the XGI cache in data/xgi_cache (the pickles written by load_xgi_cached on
the machine that ran the original scan). Three outputs in docs/results:

empirical_scan.csv   : every dataset of the screen, weighted and unweighted, on
                       the common component (k2 >= 1) and on the k2 >= 3 core:
                       sup_s R, sup_s zeta under mean and diag, the endpoint test,
                       the screen flag, and R_N, zeta_N of N(s) with its own flag
empirical_nulls.csv  : science gallery (and any --null-datasets), the four nulls of
                       the paper with the same seeds, every observable above
empirical_ritz.csv   : science gallery, Ritz bounds on sup R and sup zeta from the
                       trial spaces of the paper plus the pre-specified
                       low_modes_uncut (two lowest modes of each layer, no cut)

    python scripts/empirical_screen.py
    python scripts/empirical_screen.py --parts scan
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import realdata_cell_bound as rcb  # noqa: E402
import realdata_crossorder_scan as rcs  # noqa: E402
import realdata_null as rn  # noqa: E402
from hosync.empirical import (  # noqa: E402
    build_two_layer,
    counts_from_xgi,
    degree_binned_permutation,
    load_xgi_cached,
    permute_triadic,
    screen_flag,
)
from hosync.observables import NORMS, lowest_eigs  # noqa: E402
from hosync.observables.exact import _sup_unimodal, exact_sup_observables, rw_observables  # noqa: E402
from hosync.observables.spectral import pairwise_laplacian, triadic_laplacian  # noqa: E402
from hosync.structures import GenerationError  # noqa: E402

OUT = Path("docs/results")


def layers(tl):
    """Mean-normalized A, B and the layer degrees of a two-layer core."""
    n = tl.n_nodes
    l1 = pairwise_laplacian(tl.edges, n, tl.edge_weights)
    l2 = triadic_laplacian(tl.triangles, n, tl.triangle_weights)
    k1 = np.asarray(l1.diagonal(), dtype=float)
    k2 = np.asarray(l2.diagonal(), dtype=float) / 2.0
    return l1 / k1.mean(), l2 / k2.mean(), k1, k2


def observe(tl) -> dict:
    """Grid-free observables of one core under mean, diag and N(s)."""
    a, b, k1, k2 = layers(tl)
    ex = exact_sup_observables(a, b)
    va, vb = ex.pop("_va"), ex.pop("_vb")
    out = {k: v for k, v in ex.items() if not k.startswith("_")}
    pn_a, pn_b = float(1 / np.sum(va**4)), float(1 / np.sum(vb**4))
    dm_a, dm_b = float(va**2 @ k1 / k1.mean()), float(vb**2 @ k2 / k2.mean())
    sin2 = 1.0 - float(va @ vb) ** 2
    out.update({"n_nodes": tl.n_nodes, "n_edges": len(tl.edges), "n_triangles": len(tl.triangles)})
    out["k1_mean"] = float(np.mean(np.bincount(tl.edges.ravel(), minlength=tl.n_nodes)))
    out["k2_mean"] = float(np.mean(np.bincount(tl.triangles.ravel(), minlength=tl.n_nodes)))
    out.update({"sin2_A_B": sin2, "pn_v2_A": pn_a, "pn_v2_B": pn_b})
    out.update({"deg_mass_v2_A": dm_a, "deg_mass_v2_B": dm_b})
    out["flag"] = screen_flag(sin2, pn_a, pn_b, dm_a, dm_b)
    rw = rw_observables(a, b)
    out.update({k: v for k, v in rw.items() if not k.startswith("_")})
    out["N_flag"] = screen_flag(
        rw["N_sin2_A_B"],
        rw["N_pn_v2_A"],
        rw["N_pn_v2_B"],
        rw["N_deg_mass_v2_A"],
        rw["N_deg_mass_v2_B"],
    )
    out["superdiffusive_mean_diag"] = bool(min(out["zeta_sup_mean"], out["zeta_sup_diag"]) > 1e-9)
    out["superdiffusive_N"] = bool(out["N_zeta_sup"] > 1e-9)
    return out


def scan(datasets) -> pd.DataFrame:
    """Every dataset, weighting and core."""
    rows = []
    for name in datasets:
        counts, _ = counts_from_xgi(load_xgi_cached(name))
        for weighted in (False, True):
            for min_k2 in (1, 3):
                rec = {"dataset": name, "weighted": weighted, "min_k2": min_k2}
                try:
                    tl = build_two_layer(counts, None, weighted=weighted, min_k2=min_k2)
                    rec.update(observe(tl))
                    rec["status"] = "ok"
                except ValueError as exc:
                    rec["status"] = f"no two-layer core: {exc}"
                rows.append(rec)
                print(name, weighted, min_k2, rec["status"][:40], flush=True)
    return pd.DataFrame(rows)


def nulls(name: str, samples: int, perms: int) -> pd.DataFrame:
    """The paper's four nulls on the unweighted k2 >= 3 core, same seeds as before."""
    counts, _ = counts_from_xgi(load_xgi_cached(name))
    tl = build_two_layer(counts, None, weighted=False, min_k2=3)
    rows = [{"dataset": name, "mode": "observed", "sample": -1, **observe(tl)}]
    for mode in ("triadic", "both"):
        rng = np.random.default_rng([20261109, 3, len(mode), sum(map(ord, name))])
        for i in range(samples):
            try:
                null = rn.rewire(tl, mode, rng)
                rows.append({"dataset": name, "mode": mode, "sample": i, **observe(null)})
            except (GenerationError, ValueError, np.linalg.LinAlgError, RuntimeError):
                continue
    d2 = np.bincount(tl.triangles.ravel(), minlength=tl.n_nodes).astype(float)
    for mode in ("free", "binned"):
        rng = np.random.default_rng([20261110, 3, len(mode), sum(map(ord, name))])
        for i in range(perms):
            perm = (
                rng.permutation(tl.n_nodes)
                if mode == "free"
                else degree_binned_permutation(d2, 8, rng)
            )
            try:
                rows.append(
                    {
                        "dataset": name,
                        "mode": mode,
                        "sample": i,
                        **observe(permute_triadic(tl, perm)),
                    }
                )
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                continue
    return pd.DataFrame(rows)


def ritz(name: str) -> pd.DataFrame:
    """Ritz bounds on sup R and sup zeta_g from every trial space."""
    counts, _ = counts_from_xgi(load_xgi_cached(name))
    tl = build_two_layer(counts, None, weighted=False, min_k2=3)
    a, b, _, _ = layers(tl)
    _, xa = lowest_eigs(a, 3, vectors=True)
    _, xb = lowest_eigs(b, 3, vectors=True)
    ex = exact_sup_observables(a, b)
    lam_a, lam_b = ex["lam2_A"], ex["lam2_B"]
    spaces = rcb.bases(tl, xa, xb)
    spaces["low_modes_uncut"] = np.column_stack([xa[:, 1], xa[:, 2], xb[:, 1], xb[:, 2]])
    rows = [
        {
            "space": "exact",
            "rank": tl.n_nodes - 1,
            "R_sup": ex["R_sup"],
            **{f"zeta_sup_{g}": ex[f"zeta_sup_{g}"] for g in NORMS},
        }
    ]
    for space, basis in spaces.items():
        centered = basis - basis.mean(axis=0, keepdims=True)
        u, sv, _ = np.linalg.svd(centered, full_matrices=False)
        q = u[:, sv > 1e-10 * max(1.0, float(sv.max()))]
        qa, qb = q.T @ (a @ q), q.T @ (b @ q)

        def lam(t, qa=qa, qb=qb):
            return float(np.linalg.eigvalsh((1.0 - t) * qa + t * qb)[0])

        rec = {"space": space, "rank": q.shape[1]}
        rec["R_sup"] = _sup_unimodal(lambda t: lam(t) / ((1 - t) * lam_a + t * lam_b) - 1)[1]
        for g_name, g in NORMS.items():
            top = max(lam_a, g * lam_b)
            rec[f"zeta_sup_{g_name}"] = _sup_unimodal(
                lambda t, g=g, top=top: lam(t) / (((1 - t) + t / g) * top) - 1
            )[1]
        rows.append(rec)
    return pd.DataFrame(rows)


def curves(names=("science-gallery", "contact-high-school"), n_t: int = 101) -> pd.DataFrame:
    """R(t), zeta_g(t) and R_N(s), zeta_N(s) on a fine grid for the unweighted k2 >= 3 cores."""
    from hosync.observables.exact import Mixture, lam2_deflated, rw_normalized

    rows = []
    for name in names:
        counts, _ = counts_from_xgi(load_xgi_cached(name))
        tl = build_two_layer(counts, None, weighted=False, min_k2=3)
        a, b, _, _ = layers(tl)
        ex = exact_sup_observables(a, b)
        lam_a, lam_b = ex["lam2_A"], ex["lam2_B"]
        mix = Mixture(a, b)
        na, za, da = rw_normalized(a, b, 0.0)
        nb, zb, db = rw_normalized(a, b, 1.0)
        la_n = float(lam2_deflated(na, z=za)[0][0])
        lb_n = float(lam2_deflated(nb, z=zb)[0][0])
        m_a, m_b = float(da.sum()), float(db.sum())
        for t in np.linspace(0.0, 1.0, n_t):
            lam = mix(t)
            m, z, _ = rw_normalized(a, b, t)
            lam_n = float(lam2_deflated(m, z=z)[0][0])
            ell = ((1 - t) * m_a * la_n + t * m_b * lb_n) / ((1 - t) * m_a + t * m_b)
            rec = {"dataset": name, "s": t, "R": lam / ((1 - t) * lam_a + t * lam_b) - 1}
            for g_name, g in NORMS.items():
                rec[f"zeta_{g_name}"] = lam / (((1 - t) + t / g) * max(lam_a, g * lam_b)) - 1
            rec["R_N"] = lam_n / ell - 1
            rec["zeta_N"] = lam_n / max(la_n, lb_n) - 1
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the requested parts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["scan", "nulls", "ritz", "curves"])
    ap.add_argument("--datasets", nargs="+", default=list(rcs.DEFAULT_DATASETS))
    ap.add_argument("--null-datasets", nargs="+", default=["science-gallery"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--perms", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if "scan" in args.parts:
        scan(args.datasets).to_csv(OUT / "empirical_scan.csv", index=False, float_format="%.6g")
    if "nulls" in args.parts:
        frames = [nulls(n, args.samples, args.perms) for n in args.null_datasets]
        pd.concat(frames).to_csv(OUT / "empirical_nulls.csv", index=False, float_format="%.6g")
    if "ritz" in args.parts:
        ritz("science-gallery").to_csv(OUT / "empirical_ritz.csv", index=False, float_format="%.6g")
    if "curves" in args.parts:
        curves().to_csv(OUT / "empirical_curves.csv", index=False, float_format="%.6g")
    print(f"done in {time.time() - t0:.0f}s; outputs in {OUT}")


if __name__ == "__main__":
    main()
