"""Cross-layer label-permutation null for the real-data screen.

The triadic layer is relabelled by a node permutation, so each order keeps
its structure exactly and only the node correspondence between the orders is
destroyed. Two variants:

free    : uniform random permutation (the ground-state cosine c of L_sym changes)
binned  : nodes exchanged only within consecutive bins of the triadic-degree
          ranking (--bin-size), so each node keeps nearly its own triadic degree
          and c is nearly preserved

Observed values are compared with --samples permutations. Under the free null
the two orders are maximally misaligned with intact communities, so zeta and
sin^2 there are an upper reference: an observed sin^2 well below the null
means the orders share structure; an observed zeta at or above the null means
the data are as superdiffusive as fully scrambled orders.

    python scripts/realdata_permutation_null.py
    python scripts/realdata_permutation_null.py --datasets science-gallery --samples 300
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hosync.empirical import (
    build_two_layer,
    counts_from_xgi,
    degree_binned_permutation,
    load_xgi_cached,
    permute_triadic,
    two_layer_observables,
)

DEFAULT = ("science-gallery", "contact-high-school", "contact-primary-school")
COLS = (
    "zeta_max_sumB_mean",
    "zeta_max_sumB_diag",
    "zeta_max_driveA_mean",
    "zeta_max_driveA_diag",
    "R_max_sumB_mean",
    "sin2_A_B",
    "zeta_max_sumB_sym",
    "rw_sin2_A_B",
    "ground_cos_sym",
    "lam1_over_lam2_max_sumB_sym",
)


def main() -> None:
    """Observed against permutation nulls per dataset and core."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT))
    ap.add_argument("--min-k2", nargs="+", type=int, default=[3])
    ap.add_argument("--modes", nargs="+", choices=["free", "binned"], default=["free", "binned"])
    ap.add_argument("--bin-size", type=int, default=8)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261110)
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
            obs = two_layer_observables(tl)
            n = tl.n_nodes
            d2 = np.bincount(tl.triangles.ravel(), minlength=n).astype(float)
            for mode in args.modes:
                t0 = time.time()
                rng = np.random.default_rng([args.seed, min_k2, len(mode), sum(map(ord, name))])
                rows = []
                for i in range(args.samples):
                    if mode == "free":
                        perm = rng.permutation(n)
                    else:
                        perm = degree_binned_permutation(d2, args.bin_size, rng)
                    try:
                        o = two_layer_observables(permute_triadic(tl, perm))
                    except (ValueError, np.linalg.LinAlgError, RuntimeError):
                        continue
                    rows.append({c: o[c] for c in COLS} | {"sample": i, "flag": o["flag"]})
                nd = pd.DataFrame(rows)
                samples += [{"dataset": name, "min_k2": min_k2, "mode": mode, **r} for r in rows]
                rec = {
                    "dataset": name,
                    "min_k2": min_k2,
                    "mode": mode,
                    "n_nodes": n,
                    "samples_ok": len(nd),
                    "obs_flag": obs["flag"],
                }
                for c in COLS:
                    v = nd[c].to_numpy(float)
                    rec[f"{c}_obs"] = obs[c]
                    rec[f"{c}_null_mean"] = float(np.mean(v))
                    rec[f"{c}_null_sd"] = float(np.std(v))
                    rec[f"{c}_p_upper"] = float(np.mean(v >= obs[c]))
                    rec[f"{c}_p_lower"] = float(np.mean(v <= obs[c]))
                rec["null_frac_peripheral"] = float((nd["flag"] == "peripheral").mean())
                summary.append(rec)
                print(
                    f"[{name} k2>={min_k2} {mode}] {len(nd)} samples, {time.time() - t0:.0f}s",
                    flush=True,
                )
    pd.DataFrame(samples).to_csv(out / "perm_samples.csv", index=False, float_format="%.6g")
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "perm_summary.csv", index=False, float_format="%.6g")
    show = ["dataset", "min_k2", "mode", "n_nodes", "samples_ok"]
    for c in ("zeta_max_sumB_mean", "sin2_A_B", "ground_cos_sym"):
        show += [f"{c}_obs", f"{c}_null_mean", f"{c}_p_upper", f"{c}_p_lower"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(sm[show].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\nwrote {out / 'perm_summary.csv'}")


if __name__ == "__main__":
    main()
