# hosync

Code, result tables and manuscript for

> P. Yadav, *Cross-order community alignment controls when group interactions
> speed up diffusion* (manuscript submitted to Physical Review E).

The paper studies the spectral gap of multiorder Laplacians that mix pairwise
and triadic interactions: a hypergraph stochastic block model with exact
degrees, exact suprema of the non-additive residual and of the superdiffusion
index over the mixing weight, the detectability threshold of the triadic layer,
degree heterogeneity with a random-walk normalized mixture, and an empirical
screen of hypergraphs from XGI-data.

## Environment

Python 3.12 in a uv virtual environment:

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -e ".[dev]"

## Check the paper

    pytest
    python scripts/paper_numbers.py --check

The second command recomputes every decimal number and percentage quoted in
paper/main.tex from the committed result tables and fails on any mismatch;
docs/number_trace.md is its written output.

## Layout

- src/hosync/structures: hypergraph generators (two-block higher-order SBM with
  exact degrees, heterogeneous degree sequences, r-uniform layers)
- src/hosync/observables: multiorder Laplacian, spectra, grid-free suprema and
  the random-walk normalized mixture
- src/hosync/probes: threshold forms, hypertree overlap, heterogeneity probes
- src/hosync/empirical.py: loaders and the two-layer analysis of empirical
  hypergraphs
- scripts: runs, analyses, figures, Table I and the number trace
- tests: unit tests

## Manuscript and reproduction

- paper/main.tex, paper/main.pdf: the manuscript (REVTeX 4.2, PRE).
- scripts/paper_numbers.py: traces every decimal number of the manuscript to a
  committed table; docs/number_trace.md is its output.
- Result tables: docs/final_runs, docs/results (with per-instance data in
  docs/results/raw), docs/phase1, docs/phase2.
- Figures: scripts/synthetic_analyze.py (F1 to F4), scripts/phase1_analyze.py
  (F5), scripts/figure_empirical.py (F6);
  Table I: scripts/table_empirical.py.
- Pre-registration of the test in Sec. V: docs/phase2/PREREGISTRATION.md,
  written on 2026-11-29 before any of its datasets was loaded, with two dated
  amendments.
