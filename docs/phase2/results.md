# Phase 2 results

Baseline recomputed: 10 settings, median sin2 0.259, Spearman 0.782

## Verdicts

prediction        verdict  value  n
        P1   inconclusive    NaN  0
        P2   inconclusive    NaN  0
        P3 not applicable    0.0  4
        P4    exploratory    0.0 16
        P5         passed    NaN  4

## P1, P2

Non-peripheral settings (mean-normalized screen): 0


P1: Spearman rho = nan over 0 settings -> inconclusive
P2: median sin2 = nan (baseline 0.26) over 0 settings -> inconclusive

## P3 and unweighted nulls

- P3: no unweighted core has a non-peripheral Fiedler pair with sin2 < 0.5; the prediction does not apply to any new dataset.

          dataset     mode        flag   sin2  R_obs  qualifies_P3  samples  frac_R_above  frac_zeta_sup_mean_reach  frac_zeta_sup_diag_reach  frac_N_zeta_sup_reach  frac_peripheral  null_R_mean  null_R_sd  fallback_samples
0    senate-bills  triadic  peripheral  0.999  0.288         False      100         0.170                     0.060                     0.110                    1.0              1.0        0.278      0.024                 0
1    senate-bills     both  peripheral  0.999  0.288         False      100         0.350                     0.060                     0.120                    1.0              1.0        0.291      0.046                 0
2     house-bills  triadic  peripheral  0.981  0.989         False      100         0.010                     1.000                     0.500                    1.0              1.0        0.735      0.076                 0
3     house-bills     both  peripheral  0.981  0.989         False       99         0.020                     1.000                     0.545                    1.0              1.0        0.416      0.151                 2
4    tags-math-sx  triadic  peripheral  1.000  0.080         False      100         0.120                     0.130                     1.000                    1.0              1.0        0.056      0.034               100
5    tags-math-sx     both  peripheral  1.000  0.080         False       94         0.734                     0.117                     1.000                    1.0              1.0        0.175      0.119                94
6  cs-cocitations  triadic  peripheral  0.563  0.379         False      100         1.000                     0.000                     0.670                    1.0              1.0        1.041      0.076                14
7  cs-cocitations     both  peripheral  0.563  0.379         False      100         1.000                     0.020                     0.780                    1.0              1.0        0.712      0.104                33

## P4 (exploratory)

- settings: 16; per. 7; ext. 0; ext._N 5; all three 0
  - senate-bills unweighted component: zeta mean 0.0000, diag 0.0000, N 0.0094, flag peripheral, N_flag aligned
  - senate-bills unweighted k2>=3 core: zeta mean 0.0044, diag 0.0325, N 0.0098, flag peripheral, N_flag aligned
  - house-bills unweighted component: zeta mean 0.2170, diag 0.6343, N 0.0646, flag peripheral, N_flag partial
  - house-bills unweighted k2>=3 core: zeta mean 0.0000, diag 0.0540, N 0.0856, flag peripheral, N_flag peripheral
  - house-bills weighted component: zeta mean 0.0840, diag 0.4347, N 0.0209, flag peripheral, N_flag misaligned
  - house-bills weighted k2>=3 core: zeta mean 0.0000, diag 0.0274, N 0.0178, flag peripheral, N_flag misaligned
  - cs-cocitations unweighted component: zeta mean 0.2027, diag 0.0000, N 0.0011, flag peripheral, N_flag peripheral
  - cs-cocitations unweighted k2>=3 core: zeta mean 0.2298, diag 0.1263, N 0.0429, flag peripheral, N_flag peripheral
  - cs-cocitations weighted component: zeta mean 0.2027, diag 0.0000, N 0.0011, flag peripheral, N_flag peripheral
  - cs-cocitations weighted k2>=3 core: zeta mean 0.2298, diag 0.1263, N 0.0429, flag peripheral, N_flag peripheral

## P5 and weighted nulls

- P5 science-gallery min_k2=1 carry: sin2 0.165, fraction above observed 1.00 of 99 -> passed
- P5 science-gallery min_k2=1 strength: sin2 0.165, fraction above observed 1.00 of 100 -> passed
- P5 invs15 min_k2=3 carry: sin2 0.337, fraction above observed 1.00 of 100 -> passed
- P5 invs15 min_k2=3 strength: sin2 0.337, fraction above observed 1.00 of 100 -> passed

            dataset  min_k2   variant     mode   sin2  R_obs  samples  frac_R_above  frac_zeta_sup_mean_reach  frac_zeta_sup_diag_reach  frac_N_zeta_sup_reach  frac_peripheral  null_R_mean  null_R_sd
0   science-gallery       3     carry  triadic  0.793  0.532      100         1.000                     0.010                     0.000                  0.990            1.000        2.675      0.388
1   science-gallery       3     carry     both  0.793  0.532      100         0.240                     0.010                     0.000                  1.000            1.000        0.411      0.279
2   science-gallery       3  strength  triadic  0.793  0.532      100         1.000                     0.000                     0.000                  0.000            1.000        3.010      0.169
3   science-gallery       3  strength     both  0.793  0.532      100         0.050                     0.000                     0.000                  0.000            1.000        0.380      0.057
4   science-gallery       1     carry  triadic  0.165  0.267       99         1.000                     0.606                     0.949                  1.000            1.000        1.884      0.919
5   science-gallery       1     carry     both  0.165  0.267      100         0.850                     0.650                     0.940                  1.000            1.000        0.750      0.472
6   science-gallery       1  strength  triadic  0.165  0.267      100         1.000                     0.200                     0.720                  0.800            1.000        1.452      0.106
7   science-gallery       1  strength     both  0.165  0.267      100         0.450                     0.320                     0.830                  1.000            1.000        0.409      0.441
8            invs13       1     carry  triadic  0.644  0.658       87         1.000                     0.966                     1.000                  0.920            0.943        1.636      0.467
9            invs13       1     carry     both  0.644  0.658       85         0.953                     0.953                     1.000                  0.835            1.000        1.603      0.813
10           invs13       1  strength  triadic  0.644  0.658      100         0.630                     0.360                     1.000                  0.010            1.000        0.830      0.272
11           invs13       1  strength     both  0.644  0.658       97         0.268                     0.381                     0.979                  0.000            1.000        0.583      0.275
12           invs15       3     carry  triadic  0.337  0.192      100         1.000                     0.700                     1.000                  1.000            1.000        0.539      0.237
13           invs15       3     carry     both  0.337  0.192      100         0.980                     0.930                     0.980                  1.000            1.000        1.020      0.566
14           invs15       3  strength  triadic  0.337  0.192      100         1.000                     1.000                     1.000                  0.140            1.000        0.357      0.028
15           invs15       3  strength     both  0.337  0.192      100         1.000                     1.000                     1.000                  0.000            1.000        0.268      0.020

## Exploratory, not pre-registered: degree-normalized screen

- senate-bills unweighted component: N sin2 0.054, sup R_N 0.031, aligned
- senate-bills unweighted k2>=3 core: N sin2 0.053, sup R_N 0.031, aligned
- senate-bills weighted component: N sin2 0.340, sup R_N 0.101, misaligned
- senate-bills weighted k2>=3 core: N sin2 0.350, sup R_N 0.101, misaligned
- house-bills unweighted component: N sin2 0.180, sup R_N 0.092, partial
- house-bills weighted component: N sin2 0.675, sup R_N 0.167, misaligned
- house-bills weighted k2>=3 core: N sin2 0.769, sup R_N 0.150, misaligned
- tags-math-sx weighted component: N sin2 0.103, sup R_N 0.012, partial
- tags-math-sx weighted k2>=3 core: N sin2 0.074, sup R_N 0.012, aligned
- new datasets: 9 settings, median N sin2 0.180, Spearman(N sin2, sup R_N) 0.850
- earlier 13 datasets: 28 settings, median N sin2 0.189, Spearman 0.555
- mean screen: smaller participation number 1.01 to 15.57, smaller degree mass 0.003 to 0.294

## Observed rows: hybrid solver against scan_new

          dataset  R_sup  zeta_sup_mean  zeta_sup_diag  N_R_sup  N_zeta_sup  sin2_A_B  max
0    senate-bills    0.0            0.0            0.0      0.0         0.0       0.0  0.0
1     house-bills    0.0            0.0            0.0      0.0         0.0       0.0  0.0
2    tags-math-sx    0.0            0.0            0.0      0.0         0.0       0.0  0.0
3  cs-cocitations    0.0            0.0            0.0      0.0         0.0       0.0  0.0

