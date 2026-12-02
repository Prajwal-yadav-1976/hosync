"""Label-free cross-order screen of empirical hypergraphs from XGI-data.

For each dataset and weighting: L1 from size-2 and L2 from size-3 hyperedges
on the nodes in both layers' common connected component (min_k2 = 1) and on
its core where every node lies in at least 3 triangles (min_k2 = 3).

Two questions are kept apart:

- Stability: is the Fiedler pair of A and B, which sets lambda2 of L(s) and so
  R and zeta, a community mode or a few weakly attached nodes? "flag" is
  "peripheral" when either Fiedler vector has participation number below 10
  nodes or degree mass below 0.5 (hosync.empirical.screen_flag); otherwise it
  is the alignment label of sin^2 between the two Fiedler vectors.
- Mesoscale: do the two orders follow the same communities at all? sin^2 of
  the principal angles between the k_sub lowest degree-corrected
  (random-walk) modes of each layer; "mesoscale_flag" labels the smallest
  angle, and dc_n_shared counts angles with sin^2 < 0.1.

When a categorical node attribute exists, class-span fractions are added.
Thresholds are screening heuristics, not tests.

Run locally (needs internet for xgi.load_xgi_data):

    python scripts/realdata_crossorder_scan.py
    python scripts/realdata_crossorder_scan.py --datasets email-enron hospital-lyon
    python scripts/realdata_crossorder_scan.py --label-attr hospital-lyon=type
    python scripts/realdata_crossorder_scan.py --list
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from hosync.empirical import (
    SYM_LAM1_RATIO_MAX,
    build_two_layer,
    counts_from_xgi,
    guess_label_attribute,
    load_xgi_cached,
    node_attribute_labels,
    two_layer_observables,
)
from hosync.observables import VARIANTS

DEFAULT_DATASETS = (
    "contact-primary-school",
    "contact-high-school",
    "hospital-lyon",
    "invs13",
    "invs15",
    "sfhh-conference",
    "hypertext-conference",
    "malawi-village",
    "science-gallery",
    "email-enron",
    "email-eu",
    "senate-committees",
    "house-committees",
)


def parse_label_overrides(items: list[str]) -> dict[str, str]:
    """Parse name=attribute pairs."""
    out = {}
    for item in items:
        name, _, attr = item.partition("=")
        if not attr:
            raise SystemExit(f"--label-attr expects name=attribute, got {item!r}")
        out[name] = attr
    return out


def list_datasets() -> None:
    """Print the XGI-data index (xgi prints it itself and may return None)."""
    import xgi

    try:
        index = xgi.load_xgi_data()
    except Exception as exc:
        raise SystemExit(f"could not load the XGI-data index: {exc}") from exc
    if isinstance(index, dict):
        print("\n".join(sorted(map(str, index))))
    elif isinstance(index, list | tuple):
        print("\n".join(map(str, index)))


def screen_dataset(
    name: str,
    label_attr: str | None,
    min_k2_values: tuple[int, ...],
    weightings: tuple[bool, ...],
    max_raw_nodes: int,
    max_nodes: int,
    k_sub: int,
) -> list[dict]:
    """Load one XGI dataset and return one row per (weighting, min_k2)."""

    t0 = time.time()
    hypergraph = load_xgi_cached(name)
    counts, order = counts_from_xgi(hypergraph)
    sizes = Counter(len(e) for e in counts)
    base = {
        "dataset": name,
        "raw_nodes": len(order),
        "raw_unique_hyperedges": len(counts),
        "raw_size2": sizes.get(2, 0),
        "raw_size3": sizes.get(3, 0),
    }
    if len(order) > max_raw_nodes:
        return [{**base, "status": f"skipped: raw_nodes > {max_raw_nodes}"}]
    attr = label_attr or guess_label_attribute(hypergraph)
    labels, n_missing = (None, 0)
    if attr is not None:
        labels, n_missing = node_attribute_labels(hypergraph, order, attr)
    base["label_attr"] = attr or ""
    base["labels_missing"] = n_missing
    rows = []
    for weighted in weightings:
        for min_k2 in min_k2_values:
            row = {**base, "weighting": "weighted" if weighted else "unweighted"}
            row["min_k2"] = min_k2
            try:
                tl = build_two_layer(counts, labels, weighted=weighted, min_k2=min_k2)
            except ValueError as exc:
                rows.append({**row, "status": f"no two-layer core: {exc}"})
                continue
            if tl.n_nodes > max_nodes:
                rows.append({**row, "n_nodes": tl.n_nodes, "status": f"skipped: n > {max_nodes}"})
                continue
            if tl.n_nodes < k_sub + 3:
                rows.append({**row, "n_nodes": tl.n_nodes, "status": "skipped: too few nodes"})
                continue
            row.update(two_layer_observables(tl, k_sub=k_sub))
            row["status"] = "ok"
            rows.append(row)
    for row in rows:
        row["seconds"] = round(time.time() - t0, 1)
    return rows


def main() -> None:
    """Screen each dataset, write a CSV and print a compact table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--label-attr", nargs="*", default=[], help="name=attribute overrides")
    ap.add_argument("--min-k2", nargs="+", type=int, default=[1, 3])
    ap.add_argument(
        "--weightings",
        nargs="+",
        choices=["unweighted", "weighted"],
        default=["unweighted", "weighted"],
        help="weighted counts each hyperedge with its multiplicity",
    )
    ap.add_argument("--k-sub", type=int, default=4, help="degree-corrected modes per layer")
    ap.add_argument("--max-raw-nodes", type=int, default=200_000)
    ap.add_argument("--max-nodes", type=int, default=20_000)
    ap.add_argument("--out", default="docs/realdata_scan")
    ap.add_argument("--list", action="store_true", help="print the XGI-data index and exit")
    args = ap.parse_args()
    if args.list:
        list_datasets()
        return

    overrides = parse_label_overrides(args.label_attr)
    weightings = tuple(w == "weighted" for w in args.weightings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for name in args.datasets:
        print(f"[{name}] loading", flush=True)
        try:
            rows += screen_dataset(
                name,
                overrides.get(name),
                tuple(args.min_k2),
                weightings,
                args.max_raw_nodes,
                args.max_nodes,
                args.k_sub,
            )
        except Exception as exc:
            rows.append({"dataset": name, "status": f"error: {type(exc).__name__}: {exc}"})
        print(f"[{name}] {rows[-1].get('status')}", flush=True)

    df = pd.DataFrame(rows)
    path = out / "crossorder_scan.csv"
    if not df["status"].eq("ok").any():
        print("no dataset loaded (network?); not overwriting " + str(path))
        raise SystemExit(2)
    failed = sorted(set(df.loc[df["status"].str.startswith("error"), "dataset"]))
    if failed and path.exists():
        old = pd.read_csv(path)
        keep = old[old["dataset"].isin(failed) & old["status"].eq("ok")]
        if not keep.empty:
            print(f"load failed for {failed}; keeping their previous rows from {path}")
            keep = keep.assign(from_previous_run=True)
            df = pd.concat([df[~df["dataset"].isin(keep["dataset"])], keep], ignore_index=True)
    df.to_csv(path, index=False, float_format="%.6g")
    keys = ["dataset", "weighting", "min_k2", "status", "n_nodes", "k2_min"]
    keys += ["sin2_A_B", "pn_v2_A", "pn_v2_B", "deg_mass_v2_A", "deg_mass_v2_B", "flag"]
    keys += ["dc_sin2_fiedler", "dc_sin2_sub_min", "dc_n_shared", "mesoscale_flag"]
    keys += ["R_max_sumB_mean", "zeta_max_sumB_mean", "zeta_max_sumB_diag"]
    keys += ["rw_pn_v2_A", "rw_pn_v2_B", "rw_flag", "R_max_sumB_sym", "zeta_max_sumB_sym"]
    keys += ["ground_cos_sym", "lam1_over_lam2_max_sumB_sym", "R_min_sumB_sym"]
    keys += ["label_attr", "class_span_dc_A", "class_span_dc_B"]
    shown = [k for k in keys if k in df.columns]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df[shown].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    zeta_cols = [f"zeta_max_{v}" for v in VARIANTS if f"zeta_max_{v}" in df.columns]
    if zeta_cols and "flag" in df.columns:
        ok = df["status"].eq("ok")
        everywhere = (df[zeta_cols] > 0).all(axis=1) & ok
        real = everywhere & df["flag"].ne("peripheral")
        print("\nzeta > 0 under all four conventions, Fiedler pair not peripheral:")
        hits = df.loc[real, ["dataset", "weighting", "min_k2", "flag"]]
        print("none" if hits.empty else hits.to_string(index=False))
        artifacts = df.loc[everywhere & ~real, ["dataset", "weighting", "min_k2"]]
        if not artifacts.empty:
            print("\nzeta > 0 everywhere but peripheral (not mesoscale superdiffusion):")
            print(artifacts.to_string(index=False))
    if "zeta_max_sumB_sym" in df.columns:
        ok = df["status"].eq("ok")
        sym_hit = ok & (df["zeta_max_sumB_sym"] > 0) & df["rw_flag"].ne("peripheral")
        reliable = df["lam1_over_lam2_max_sumB_sym"] < SYM_LAM1_RATIO_MAX
        cols = [
            "dataset",
            "weighting",
            "min_k2",
            "rw_flag",
            "zeta_max_sumB_sym",
            "lam1_over_lam2_max_sumB_sym",
        ]
        print(
            f"\nzeta > 0 under L_sym(s), random-walk pair not peripheral, "
            f"max lambda1/lambda2 < {SYM_LAM1_RATIO_MAX}:"
        )
        hits = df.loc[sym_hit & reliable, cols]
        print("none" if hits.empty else hits.to_string(index=False))
        mixed = df.loc[sym_hit & ~reliable, cols]
        if not mixed.empty:
            print(
                "\nzeta > 0 under L_sym(s) but lambda1/lambda2 too large (ground-state mismatch):"
            )
            print(mixed.to_string(index=False))
    if "mesoscale_flag" in df.columns:
        mis = df.loc[df["mesoscale_flag"].eq("misaligned"), ["dataset", "weighting", "min_k2"]]
        print("\nmesoscale misalignment candidates (degree-corrected subspaces):")
        print("none" if mis.empty else mis.to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
