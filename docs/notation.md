# Notation map

Internal convention for hosync, and how each source paper maps onto it.

## Internal symbols

- sigma      : pairwise coupling strength
- sigma_s    : symmetric triadic coupling, function sin(t_j + t_k - 2 t_i)
- sigma_as   : asymmetric triadic coupling, function sin(2 t_j - t_k - t_i)
- alpha      : cross-order BLOCK alignment of the higher-order SBM (ours)
- k1_i, k2_i : generalized degrees of node i at order 1 and 2
- K1_bar     : mean degree at order 1
- K2_bar     : mean degree at order 2
- norm       : "node" (divide by k_ell_i) or "mean" (divide by mean degree)

## Multiorder Laplacian

    L_mul = sigma * L1 / K1_bar + (sigma_s + 0.5 * sigma_as) * L2 / K2_bar

L2 is the SAME matrix for both triadic coupling functions. The 0.5 comes from
Lucas et al. Appendix B: a coupling function with integer coefficient c0 on
theta_i at order d contributes (c0 / d) times the order-d Laplacian. For the
asymmetric form c0 = 1, d = 2.

Consequence: symmetric and asymmetric triadic coupling are DEGENERATE for the
linear stability of full synchrony. They enter only as sigma_s + 0.5 sigma_as.
Any H2 signal must come from off-manifold states.

## Source papers

Skardal and Arenas, PRL 122, 248301 (2019)
- coupling K, normalized by N^2, all-to-all, PURE 2-simplex, no pairwise term
- SYMMETRIC triadic
- eta = asymmetry of the two phase-locked clusters, NOT a coupling parameter
- r1, r2 = order parameters at q = 1 and 2; Delta = Lorentzian half width
- maps to: sigma = 0, sigma_s = K, sigma_as = 0

Zhang, Skardal, Battiston, Petri, Lucas, Sci Adv 10, eado8049 (2024)
- sigma, sigma_Delta; SYMMETRIC triadic
- normalization is PER NODE: sigma / k1_i and sigma_Delta / (2 k2_i)
- ring, coupling range r, n = 83, r = 2, sigma set to 1 by rescaling time
- maps to: sigma = sigma, sigma_s = sigma_Delta, norm = node

Lucas, Cencetti, Battiston, PRR 2, 033410 (2020)
- gamma_d; normalization is by MEAN degree: gamma_d / (d! * mean K_d)
- L_d = d K_d_i delta_ij - A_d_ij ; L_mul = sum_d gamma_d L_d / mean K_d
- maps to: sigma = gamma_1, sigma_s = gamma_2, norm = mean

Muolo, Nakao, Coraggio, arXiv 2508.10992
- K1, K2; SYMMETRIC triadic; normalization by mean 1- and 2-degrees
- budget is STRUCTURAL: counts N1, N2 under cost c1 N1 + c2 N2 <= J
- separately holds K1 + K2 constant
- maps to: sigma = K1, sigma_s = K2, norm = mean

Skardal, Battiston, Lucas, Mizuhara, Petri, Zhang, arXiv 2510.09387
- K1, K2a, K2b, K3
- K2a is SYMMETRIC, K2b is ASYMMETRIC, K3 is tetradic
- normalization by mean simplicial degrees at each order
- maps to: sigma = K1, sigma_s = K2a, sigma_as = K2b

Skardal, Adhikari, Restrepo, Chaos 33, 023140 (2023)
- ASYMMETRIC triadic, all-to-all, community-wise uniform coupling
- NO network: degree heterogeneity and correlations removed by construction
- their alpha attenuates COUPLING by alpha^j, j = hyperedge members outside
  the focal community. Ours attenuates hyperedge PROBABILITY.
- the two coincide in mean field. This is validation gate G3.

## Naming collision

Their alpha and our alpha are different objects with the same symbol. In code
and captions use alpha_block for ours. State the correspondence explicitly in
the paper rather than avoiding it.

## Convention flags on every result

- norm  : node or mean
- budget: driveA (sigma K1_bar + sigma_delta K2_bar const)
          or sumB (sigma + sigma_delta const, after Muolo et al.)

Both go in every figure caption.

## Degree-normalized multiorder Laplacian L_sym(s)

    L_sym(s) = (1 - s) N1 + s N2,   N_i = D_i^-1/2 L_i D_i^-1/2,   D_i = diag(L_i)

D1 = K1 (pairwise degrees), D2 = diag(L2) = 2 K2. Each N_i has spectrum in
[0, 2] and kernel spanned by g_i = D_i^1/2 1 / |D_i^1/2 1| (connected layer).
Variant label: sumB_sym. For homogeneous degrees N1 = L1 / k1 and
N2 = L2 / (2 k2), so sumB_sym = sumB_diag exactly.

Shared ground state, and what it does to R:

- Mean normalization (A = L1 / K1_bar, B = L2 / K2_bar): A 1 = B 1 = 0, so
  lambda2(L(s)) is the minimum of the Rayleigh quotient on the common
  complement of 1 and Courant-Fischer gives R(s) >= 0 for every hypergraph.
- L_sym(s): g1 = g2 only when D1 is proportional to D2. Otherwise the kernels
  intersect only in 0, lambda1(L_sym(s)) > 0 for 0 < s < 1, there is no common
  complement, and R >= 0 is NOT a theorem. It is exact for D1 proportional to
  D2 (homogeneous or cross-layer proportional degrees) and otherwise an
  empirical statement that must be checked per instance.
- Bound (derived): with c = g1 . g2, lambda1(L_sym(s)) <= g1' L_sym(s) g1 =
  s g1' N2 g1 <= 2 s (1 - c^2), and symmetrically with g2, so
  lambda1(L_sym(s)) <= 2 (1 - c^2) min(s, 1 - s) <= 1 - c^2.
- Recorded per instance: ground_cos_sym (c), lam1_max_sumB_sym
  (max_s lambda1), lam1_bound_max_sumB_sym (1 - c^2),
  lam1_over_lam2_max_sumB_sym (max over 0 < s < 1 of lambda1 / lambda2) and
  R_min_sumB_sym (min_s R). R and zeta under sumB_sym are read as statements
  about the slowest non-trivial mode only where lambda1 / lambda2 is small.
- If an exact shared ground state is needed (for example a master stability
  reading with heterogeneous degrees), use one shared normalization
  W^-1/2 L(s) W^-1/2, or the generalized pencil L(s) v = lambda D(s) v; not
  implemented.

Axis 3 subset (N = 996, 168 regenerated instances,
docs/sym_nullspace/summary_N996.csv): rank-matched degrees give c >= 0.996,
max_s lambda1 <= 0.0025, lambda1 / lambda2 <= 0.04; independent nb1.0
degrees give c = 0.88 to 0.91, max_s lambda1 up to 0.064 and
lambda1 / lambda2 up to 0.56. min_s R stayed positive in all 168 (smallest
0.018).

Full Axis 3 run with L_sym (2026-11-10, 4608 instances, docs/axis3/summary.md):
max_s lambda1 / lambda2 stays below 0.05 for every rank-matched family and
reaches 0.48 to 0.57 for independent nb1.0 degrees (ground cosine 0.885 to
0.914). min_s R >= 0 in every instance. Where the ratio is large, DeltaR
under sumB_sym turns negative (-0.04 to -1.28), so sumB_sym results are not
used there.

Real data (docs/realdata_scan/crossorder_scan.csv): max_s lambda1 is only
0.004 to 0.031, but lambda2 is small too, so lambda1 / lambda2 reaches 0.47
(contact-high-school weighted) to 0.63 (malawi weighted). Weighted
(duration) degrees differ more between layers than counts do.

Screening rule (SYM_LAM1_RATIO_MAX in hosync.empirical): a sumB_sym result
counts only when max_s lambda1 / lambda2 < 0.1 (column sym_reliable). This is
a heuristic cut, not a test.
