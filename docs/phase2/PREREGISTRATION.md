# Phase 2 pre-registration (written 2026-11-29, before any new dataset was loaded)

None of the four datasets below has been downloaded, loaded or inspected in this
project before this file was committed. The weighted settings in Part B were
seen in the Phase 1 screen (docs/results/empirical_scan.csv); their nulls were
not run before this file.

## Part A. Four non-contact datasets

Datasets (XGI-data, fixed now, no substitution after results are seen):

| Dataset | Hyperedges record | Nodes | Hyperedges |
|---|---|---|---|
| senate-bills | co-sponsors of a Senate bill | 294 | 29157 |
| house-bills | co-sponsors of a House bill | 1494 | 60987 |
| tags-math-sx | tags on a Math StackExchange question | 1629 | 822059 |
| cs-cocitations | papers cited together | 3118 | 53886 |

Why these: their hyperedges are not cliques of people present together, so the
pairs and the triples need not share one community structure, unlike the contact
data of Sec. V. Coauthorship datasets in XGI-data all exceed one million nodes
and are left out for size; co-citation is the scholarly substitute.

Pipeline (identical to Sec. V, scripts/empirical_screen.observe): size-2
hyperedges give L1, size-3 hyperedges give L2; four settings per dataset
(unweighted or multiplicity-weighted; common connected component or core with
every node in at least three triangles); exact suprema of R and zeta under the
mean and diag normalizations and under N(s); peripheral screen (participation
number below 10 or degree mass below 0.5) on the mean-normalized and on the
degree-normalized layers; nulls on the unweighted core: degree-preserving
rewiring of the triadic layer and of both layers, 100 samples each.

Baseline from the existing 13 datasets, computed before this file: 10 of their
settings have a non-peripheral Fiedler pair, all in contact datasets. Over these,
the median sin^2(theta) between the Fiedler vectors of A and B is 0.26 and the
Spearman correlation between sin^2(theta) and sup_s R is 0.78.

Predictions, with pass/fail rules fixed now:

- **P1 (mechanism replicates).** Over the non-peripheral settings (mean-normalized
  screen) of the four new datasets, the Spearman correlation between sin^2(theta)
  and sup_s R is positive. Pass: rho > 0. Inconclusive if fewer than 4 such
  settings.
- **P2 (less alignment than contact data).** The median sin^2(theta) over the
  non-peripheral settings of the new datasets exceeds 0.26. Pass/fail on the
  median; inconclusive if fewer than 4 such settings.
- **P3 (triadic rewiring raises R in the shared-community regime).** For every new
  dataset whose unweighted core has a non-peripheral Fiedler pair with
  sin^2(theta) < 0.5, triadic rewiring gives sup_s R above the observed value in
  at least 90 of 100 samples. No direction is predicted when sin^2(theta) >= 0.5.
- **P4 (exploratory, no prediction).** Counts of settings with sup_s zeta > 0 under
  mean and diag on a non-peripheral pair, and under all three operators.

## Part B. Weighted nulls for the four weighted settings that pass all three operators

Settings: science-gallery weighted core and weighted component, invs13 weighted
component, invs15 weighted core. Two rewirings (triadic layer; both layers), two
weighted variants (carry: unique hyperedges rewired on unweighted degrees, weights
reassigned at random; strength: every unit of weight rewired, each node's strength
kept exactly), 100 samples each.

- **P5.** For the settings with sin^2(theta) < 0.5 (science-gallery weighted
  component 0.16, invs15 weighted core 0.34), triadic rewiring raises sup_s R above
  the observed value in at least 90 of 100 samples, in both variants. No direction
  is predicted for the other two.
- **Reported for every setting, no prediction:** the fraction of null samples whose
  sup_s zeta reaches the observed value under mean, diag and N(s), and the fraction
  of null samples with a peripheral Fiedler pair.

## Reporting rules

- Every prediction is reported as passed, failed or inconclusive, with the numbers,
  whatever the outcome. No dataset, setting, threshold or sample size is changed
  after the results are seen.
- Anything not listed above is labelled exploratory in the paper.

## Amendment (2026-11-29, before any result was inspected)

The first run stopped during the unweighted nulls with a division by zero: a
rewired sample had a disconnected layer, so lambda_2 = 0 and R is undefined. No
output of the run (scan or nulls) had been opened when this amendment was written.

- Unweighted null samples in which either rewired layer is disconnected are
  skipped and counted, as the weighted nulls of Part B already do. The seeds are
  unchanged, so the connected samples are the same draws as before.
- P3 and P5 are evaluated on the connected samples: pass if sup_s R exceeds the
  observed value in at least 90% of them. The number of connected samples is
  reported with each result; with fewer than 50 connected samples the prediction is
  inconclusive.
- house-bills is loaded from https://zenodo.org/records/21935645/files/house-bills.json.
  The XGI-data index points to the same record under /uploads/, which returns 404.
  Same dataset, same record; no substitution.

## Second amendment (2026-11-30, computational only)

scan_new.csv was opened on 2026-11-29 while the unweighted nulls were running; no
null result had been seen when this amendment was written. Nothing below changes a
dataset, setting, threshold, sample size, seed or pass/fail rule.

- The unweighted nulls of tags-math-sx with both layers rewired made the Lanczos
  iteration on c I - M converge very slowly (lambda_2 nearly degenerate, large
  Gershgorin shift from the hubs). The nulls are rerun with solver "hybrid": the
  same Lanczos iteration capped at 300 restarts, falling back to shift-invert
  Lanczos about a small negative shift when the cap is reached. On test instances
  the two solvers agree to 1e-11 in every eigenvalue-based quantity and to 5e-7 in
  the maximizing weights (search tolerance 1e-6). Each null row records the solver,
  the number of fallbacks and the time taken.
- Each dataset's nulls are saved to their own file, nulls_new_<dataset>.csv, and
  merged into nulls_new.csv. The observed values are those of scan_new.csv,
  computed with the original solver; the observed row is recomputed with the
  hybrid solver and the two are compared in the write-up.

File paths in this file were updated on 2026-11-30, when the result tables and
scripts were renamed; nothing else in it was changed.
