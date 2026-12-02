"""Degree-preserving null for the real-data cross-order screen.

For each dataset: build the unweighted two-layer core (as in
realdata_crossorder_scan.py), compute the observables, then rewire and
recompute on --samples null copies:

triadic : triangles reshuffled by a configuration matching of each node's
          triangle stubs (every k2_i kept, simple triangles), pairwise layer kept.
          Destroys how the triadic layer is organised relative to the pairwise
          one while keeping both degree sequences.
both    : the same for the pairwise layer as well.

A zeta > 0 that the null reproduces is a degree effect, not cross-order
community structure. Writes docs/realdata_null/null_samples.csv and
null_summary.csv (observed, null mean and sd, z, upper-tail fraction).

    python scripts/realdata_null.py
    python scripts/realdata_null.py --datasets science-gallery --samples 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hosync.empirical import (
    TwoLayer,
    build_two_layer,
    counts_from_xgi,
    load_xgi_cached,
    two_layer_observables,
)
from hosync.structures import GenerationError
from hosync.structures.sbm import _match, _repair_pairs, _repair_triangles

DEFAULT = ("science-gallery", "contact-high-school", "contact-primary-school", "hospital-lyon")
COLS = (
    "zeta_max_sumB_mean",
    "zeta_max_sumB_diag",
    "zeta_max_driveA_mean",
    "zeta_max_driveA_diag",
    "zeta_max_sumB_sym",
    "R_max_sumB_mean",
    "R_max_sumB_sym",
    "sin2_A_B",
    "rw_sin2_A_B",
    "dc_sin2_sub_min",
    "ground_cos_sym",
    "lam1_max_sumB_sym",
    "lam1_over_lam2_max_sumB_sym",
    "R_min_sumB_sym",
)


def rewire(tl: TwoLayer, mode: str, rng: np.random.Generator) -> TwoLayer:
    """Degree-preserving rewiring of the triadic layer, and of the pairwise one if mode == both."""
    n = tl.n_nodes
    k2 = np.bincount(tl.triangles.ravel(), minlength=n)
    tris = _match(k2, 3, rng)
    _repair_triangles([tris], rng, 200 * len(tris) + 10_000)
    edges = tl.edges
    if mode == "both":
        k1 = np.bincount(tl.edges.ravel(), minlength=n)
        edges = _match(k1, 2, rng)
        _repair_pairs([edges], rng, 200 * len(edges) + 10_000)
    return TwoLayer(
        node_ids=tl.node_ids,
        edges=np.asarray(edges, dtype=np.int64),
        edge_weights=np.ones(len(edges)),
        triangles=np.asarray(tris, dtype=np.int64),
        triangle_weights=np.ones(len(tris)),
        labels=None,
    )


def pick(obs: dict) -> dict:
    """The columns compared against the null."""
    return {c: obs.get(c, np.nan) for c in COLS} | {"flag": obs["flag"], "rw_flag": obs["rw_flag"]}


def main() -> None:
    """Observed against null for each dataset and core."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT))
    ap.add_argument("--min-k2", nargs="+", type=int, default=[3, 1])
    ap.add_argument("--modes", nargs="+", choices=["triadic", "both"], default=["triadic", "both"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261109)
    ap.add_argument("--out", default="docs/realdata_null")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples, summary = [], []
    for name in args.datasets:
        try:
            counts, _ = counts_from_xgi(load_xgi_cached(name))
        except RuntimeError as exc:
            print(f"[{name}] skipped: {exc}", flush=True)
            continue
        for min_k2 in args.min_k2:
            try:
                tl = build_two_layer(counts, None, weighted=False, min_k2=min_k2)
            except ValueError as exc:
                print(f"[{name} k2>={min_k2}] no core: {exc}", flush=True)
                continue
            obs = pick(two_layer_observables(tl))
            for mode in args.modes:
                t0 = time.time()
                rng = np.random.default_rng([args.seed, min_k2, len(mode), sum(map(ord, name))])
                rows = []
                for i in range(args.samples):
                    try:
                        null = rewire(tl, mode, rng)
                        rows.append(pick(two_layer_observables(null)) | {"sample": i})
                    except (GenerationError, ValueError, np.linalg.LinAlgError, RuntimeError):
                        continue
                nd = pd.DataFrame(rows)
                for r in rows:
                    samples.append({"dataset": name, "min_k2": min_k2, "mode": mode, **r})
                rec = {
                    "dataset": name,
                    "min_k2": min_k2,
                    "mode": mode,
                    "n_nodes": tl.n_nodes,
                    "samples_ok": len(nd),
                    "obs_flag": obs["flag"],
                    "obs_rw_flag": obs["rw_flag"],
                }
                for c in COLS:
                    v = nd[c].to_numpy(float) if len(nd) else np.array([np.nan])
                    mu, sd = np.nanmean(v), np.nanstd(v)
                    rec[f"{c}_obs"] = obs[c]
                    rec[f"{c}_null_mean"] = mu
                    rec[f"{c}_null_sd"] = sd
                    rec[f"{c}_z"] = (obs[c] - mu) / sd if sd > 0 else np.nan
                    rec[f"{c}_p_upper"] = float(np.mean(v >= obs[c])) if len(nd) else np.nan
                if len(nd):
                    rec["null_frac_peripheral"] = float((nd["flag"] == "peripheral").mean())
                    rec["null_frac_rw_peripheral"] = float((nd["rw_flag"] == "peripheral").mean())
                summary.append(rec)
                print(
                    f"[{name} k2>={min_k2} {mode}] {len(nd)} samples, {time.time() - t0:.0f}s",
                    flush=True,
                )
    pd.DataFrame(samples).to_csv(out / "null_samples.csv", index=False, float_format="%.6g")
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "null_summary.csv", index=False, float_format="%.6g")
    show = ["dataset", "min_k2", "mode", "n_nodes", "samples_ok", "obs_flag", "obs_rw_flag"]
    for c in ("zeta_max_sumB_mean", "zeta_max_sumB_sym", "sin2_A_B", "rw_sin2_A_B"):
        show += [f"{c}_obs", f"{c}_null_mean", f"{c}_z", f"{c}_p_upper"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(
            sm[[c for c in show if c in sm.columns]].to_string(
                index=False, float_format=lambda x: f"{x:.3g}"
            )
        )
    print(f"\nwrote {out / 'null_summary.csv'}")


if __name__ == "__main__":
    main()
