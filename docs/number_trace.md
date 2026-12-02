# Numbers in paper/main.tex and where they come from

Written by `scripts/paper_numbers.py`.

| Fragment of main.tex | Quoted | Recomputed | Source | OK |
|---|---|---|---|---|
| `falls by $78\%$ to $93\%$ as the cross-order alignment` | 78, 93 | 78.069, 92.504 | results/shared_decay.csv | yes |
| `fraction of $0.05$ to $0.20$ of the nodes, depending on $\alpha$, has changed block` | 0.05, 0.20 | 0.05, 0.2 | results/misaligned_fits.csv | yes |
| `$1056$ misaligned instances of Sec.~\ref{sec:misaligned} the supremum of this bound over $s$ is never below $\sup_sR$ (smallest gap $0.047$) and exceeds it by $14\%$ to $39\%$ on average` | 1056, 0.047, 14, 39 | 1056, 0.046796, 13.9, 39.391 | results/misaligned_fits.csv, results/raw/misaligned.csv | yes |
| `slope $0.83$ to $0.96$, intercept $-0.05$ to $+0.10$ and coefficient of determination $0.994$ to $0.9994$ within each $(\alpha,k_2)$, and slope $0.91$ with coefficient of determination $0.998$ over all instances` | 0.83, 0.96, -0.05, 0.10, 0.994, 0.9994, 0.91, 0.998 | 0.83426, 0.96106, -0.050665, 0.096721, 0.99432, 0.99938, 0.90899, 0.99774 | results/misaligned_fits.csv, results/raw/misaligned.csv | yes |
| `the bound has coefficient of determination $0.81$ to $0.98$ ($0.97$ pooled)` | 0.81, 0.98, 0.97 | 0.81031, 0.97552, 0.97158 | results/misaligned_fits.csv, results/raw/misaligned.csv | yes |
| `which lies $0.019$ to $0.10$ below $\alpha_c$ for $k_2=4$ to $25$` | 0.019, 0.10 | 0.018564, 0.10047 | Eqs. (alphac), (alphag) | yes |
| `$N=8064$, four realizations]: at $\alpha=\alpha_c-0.02$ the squared overlap of the slow mode with the block vector is $0.05$ to $0.55$ for the graph and $0.008$ to $0.09$ for the hypergraph, and for $k_2\le9$ at $\alpha_c-0.04$ it is $0.17$ to $0.41$ against at most $0.02$` | 8064, 0.02, 0.05, 0.55, 0.008, 0.09, 0.04, 0.17, 0.41, 0.02 | 8064, 0.02, 0.045374, 0.55014, 0.0080934, 0.092171, 0.04, 0.1743, 0.41368, 0.019539 | results/graph_control.csv | yes |
| `falls from $0.07$--$0.09$ at $N=1008$ to $0.02$--$0.03$ at $N=16128$ on the coarse grid` | 0.07, 0.09, 0.02, 0.03 | 0.071669, 0.092418, 0.016405, 0.033233 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `stays $0.006$ to $0.022$ above $\alpha_c$ at $N=16128$` | 0.006, 0.022 | 0.00635, 0.02221 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `places that point $0.007$ to $0.020$ above $\alpha_c$` | 0.007, 0.020 | 0.0073524, 0.020496 | hosync.probes.threshold.half_overlap_alpha | yes |
| `within $-0.0012$ to $+0.0017$ (bootstrap standard deviation $0.0006$ to $0.0023$)` | -0.0012, 0.0017, 0.0006, 0.0023 | -0.00116, 0.00172, 0.00055763, 0.0022547 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `($10$ to $21$ fine-grid points per fit)` | 10, 21 | 10, 21 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `zeros lie $-0.022$ to $+0.007$ from $\alpha_c$ (standard errors $0.003$ to $0.005$ at $\gamma=1/3$)` | -0.022, 0.007, 0.003, 0.005 | -0.02227, 0.00728, 0.0030844, 0.0048781 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `lowers the threshold by up to $0.017$` | 0.017 | 0.01677 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `the extrapolated zeros lie $-0.007$ to $+0.011$ from this rounded threshold` | -0.007, 0.011 | -0.00745, 0.01098 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `the smallest extrapolated zero lies $0.014$ to $0.078$ above $\alpha_g$, $0.029$ to $0.126$ above the binomial form and $0.032$ to $0.180$ above the Poisson form` | 0.014, 0.078, 0.029, 0.126, 0.032, 0.180 | 0.01353, 0.078201, 0.02919, 0.12567, 0.03211, 0.18037 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `$0.337\pm0.003$ ($0.327$ to $0.337$ over the three exponents) against $\alpha_c=1/3$, $\alpha_g=0.285$, $0.250$ (binomial) and $0.236$ (Poisson)` | 0.337, 0.003, 0.327, 0.337, 0.285, 0.250, 0.236 | 0.33685, 0.0030844, 0.3271, 0.33685, 0.28462, 0.25, 0.2357 | final_runs/threshold_per_N.csv, threshold_fine_per_N.csv, threshold_fine_fits.csv | yes |
| `$13$ ($N=1008$ to $16128$ with $16$ to $4$ realizations` | 1008, 16128, 16, 4 | 1008, 16128, 16, 4 | phase1/raw/uniform4.csv, phase1/uniform4_fits.csv | yes |
| `falling from $0.03$--$0.06$ at $N=1008$ to $0.012$--$0.026$ at $N=16128$` | 0.03, 0.06, 0.012, 0.026 | 0.029943, 0.062744, 0.011645, 0.026191 | phase1/raw/uniform4.csv, phase1/uniform4_fits.csv | yes |
| `lies within $0.0022$ of the hypertree value for all four $k$` | <0.0022 | 0.002194 | phase1/raw/uniform4.csv, phase1/uniform4_fits.csv | yes |
| `zeros lie $-0.014$ to $+0.010$ from the rounded threshold ($-0.025$ to $+0.001$ from` | -0.014, 0.010, -0.025, 0.001 | -0.014266, 0.009835, -0.024581, 0.001186 | phase1/raw/uniform4.csv, phase1/uniform4_fits.csv | yes |
| `smallest lies $0.039$ to $0.126$ above $\alpha_g(4)$, $0.056$ to $0.152$ above the binomial form and $0.063$ to $0.197$ above the Poisson form` | 0.039, 0.126, 0.056, 0.152, 0.063, 0.197 | 0.039144, 0.12601, 0.05618, 0.1524, 0.062719, 0.19706 | phase1/raw/uniform4.csv, phase1/uniform4_fits.csv | yes |
| `lies at $0.317$ and $0.325$, against $0.319$ and $0.322$ for two blocks at the same sizes, and at $N=16128$ the projection agrees with the two-block hypertree formula within $0.004$` | 0.317, 0.325, 0.319, 0.322, 16128, <0.004 | 0.31705, 0.32471, 0.3191, 0.32201, 16128, 0.0038097 | phase1/q3.csv, phase1/raw/q3.csv | yes |
| `$1.60$ at $k_2=4$ to $0.34$ at $k_2=25$. At $\alpha_c$ it is $0.39$ to $0.13$. It reaches a minimum of $0.12$ to $0.03$ at an $\alpha$ between $0.65$ and $0.98$, and for $k_2\ge6$ it then rises again, by a factor of up to $2.4$, toward $\alpha=0.98$, where it is $0.12$ to $0.075$` | 1.60, 0.34, 0.39, 0.13, 0.12, 0.03, 0.65, 0.98, 2.4, 0.98, 0.12, 0.075 | 1.6046, 0.34053, 0.387, 0.13152, 0.12028, 0.031607, 0.65, 0.98, 2.3628, 0.98, 0.12028, 0.074681 | results/shared_decay.csv | yes |
| `The contrast $\Delta R=[R(0)-R(0.98)]/R(0)$ is $0.78$ to $0.93$` | 0.98, 0.78, 0.93 | 0.98, 0.78069, 0.92504 | results/shared_decay.csv | yes |
| `(measured mean deviation below $0.001$, standard deviation $0.005$ to $0.012$ per instance)` | <0.001, 0.005, 0.012 | 0.00096071, 0.0045818, 0.01171 | final_runs/axis1_checks.csv | yes |
| `(measured within $0.01$ for $\alpha\le\alpha_c-0.05$)` | 0.01, 0.05 | 0.0099934, 0.05 | final_runs/axis1_checks.csv | yes |
| `($q_A=\|\langle v_A,u\rangle\|=0.990$ to $0.992$)` | 0.990, 0.992 | 0.9905, 0.99164 | results/raw/shared.csv | yes |
| `relative $2\times10^{-4}$` | <2 | 1.5291 | phase1/raw/eigen.csv, phase1/initial_slope.csv | yes |
| `holds to within $5\%$: with the cross term included the measured value is $1.90$ to $2.06$ (means over realizations for $\alpha\le\alpha_c-0.05$)` | <5, 1.90, 2.06, 0.05 | 4.9594, 1.9008, 2.0644, 0.05 | phase1/raw/eigen.csv, phase1/initial_slope.csv | yes |
| `lies within $-1.3\%$ to $+0.4\%$ of the measured slope` | -1.3, 0.4 | -1.3408, 0.36795 | phase1/raw/eigen.csv, phase1/initial_slope.csv | yes |
| `(coefficient of determination $0.9990$ to $0.9996$) vanishes at $0.99$ to $1.01$ times $\arq/q_A^2$, with $q_A^2=0.981$ to $0.983$` | 0.9990, 0.9996, 0.99, 1.01, 0.981, 0.983 | 0.99896, 0.99958, 0.99171, 1.0099, 0.98109, 0.98335 | phase1/raw/eigen.csv, phase1/initial_slope.csv | yes |
| `On the coarse grid ($43$ points with $\alpha\le\alpha_c$) the root-mean-square deviation is $0.008$` | 43, 0.008 | 43, 0.0084135 | results/shared_linear_points.csv | yes |
| `adds $21$ values $\alpha/\alpha_c=0.400,0.425,\dots,0.900$ and $8$ values from $0.95$ to $1.30$ for every $k_2$; over the resulting $181$ points with $\alpha\le\alpha_c$ the deviation is $0.010$, no single point deviates by more than $0.028$, and a free rescaling $\arq\to c\,\arq$ gives $c=0.993$` | 21, 0.400, 0.425, 0.900, 8, 0.95, 1.30, 181, 0.010, 0.028, 0.993 | 21, 0.4, 0.425, 0.9, 8, 0.95, 1.3, 181, 0.0099112, 0.027851, 0.9932 | results/shared_linear_points.csv, results/summary.md | yes |
| `(mean deviation $+0.047$ between $1.2$ and $1.3\,\alpha_c$)` | 0.047, 1.2, 1.3 | 0.046616, 1.2, 1.3 | results/shared_linear_points.csv | yes |
| `realizations) differ by $5\%$ to $11\%$` | 5, 11 | 4.5351, 10.509 | phase1/sup_over_slope.csv | yes |
| `$\arq$ is $2.09$ to $2.12$ times the Poisson value $1/\sqrt{2k_2}$, and a Poisson scale with a fitted factor ($2.09$, root-mean-square deviation $0.008$ against $0.010$)` | 2.09, 2.12, 2.09, 0.008, 0.010 | 2.0856, 2.1213, 2.093, 0.0083406, 0.0099112 | results/summary.md | yes |
| `At $N=2016$ and $8064$ the root-mean-square deviation from Eq.~\eqref{eq:linear} is $0.012$ and $0.011$ (largest single deviation $0.033$), and $\Delta R$ is $0.78$ to $0.93$ at both sizes` | 0.012, 0.011, 0.033, 0.78, 0.93 | 0.01248, 0.010765, 0.032863, 0.77798, 0.92669 | results/robust_linear.csv, results/raw/robust_k1.csv | yes |
| `where $\|\langle v_A,u\rangle\|\ge0.98$, the deviation is $0.010$ to $0.023$ (largest single deviation $0.062$)` | 0.98, 0.010, 0.023, 0.062 | 0.98197, 0.010412, 0.022846, 0.062304 | results/robust_linear.csv, results/raw/robust_k1.csv | yes |
| `with $\|\langle v_A,u\rangle\|=0.94$ to $0.95$, the residual lies above the line by up to $0.13$, and at $(10,5)$, with $0.72$ to $0.80$, by up to $0.29$` | 0.94, 0.95, 0.13, 0.72, 0.80, 0.29 | 0.94463, 0.95319, 0.12636, 0.72467, 0.79751, 0.29452 | results/robust_linear.csv, results/raw/robust_k1.csv | yes |
| `the trend reverses: $R$ is largest at $\alpha=0.98$ for every $k_2$` | 0.98, 0.98 | 0.98, 0.98 | results/robust_linear.csv, results/raw/robust_k1.csv | yes |
| `$k_2=4$ up to $\alpha=0.60$ ($1.08\,\alpha_c$; $6$ of $8$ at $1.10\,\alpha_c$, none from $1.15\,\alpha_c$), where the smaller of the two suprema falls from $0.31$ at $\alpha=0$ to $0.002$` | 0.60, 1.08, 6, 1.10, 1.15, 0.31, 0.002 | 0.6, 1.0788, 6, 1.1, 1.15, 0.31156, 0.0020388 | results/shared_onset.csv, shared_superdiffusion.csv, raw/shared.csv | yes |
| `$k_2=6$ up to $\alpha_c$ ($4$ of $8$ at $\alpha=0.45$ and $2$ of $8$ at $1.05\,\alpha_c$), where it falls from $0.059$ to $0.001$` | 4, 0.45, 2, 1.05, 0.059, 0.001 | 4, 0.45, 2, 1.05, 0.058744, 0.0014441 | results/shared_onset.csv, shared_superdiffusion.csv, raw/shared.csv | yes |
| `For $k_2=9$, $71$ of $400$ instances pass, all with suprema below $0.0004$` | 71, 400, <0.0004 | 71, 400, 0.0003496 | results/shared_onset.csv, shared_superdiffusion.csv, raw/shared.csv | yes |
| `($k_2=4$, $\alpha=0.90$: all $8$, with suprema near $0.001$)` | 0.90, 8, 8, 0.001 | 0.9, 8, 8, 0.001025 | results/raw/shared.csv | yes |
| `agrees with Eq.~\eqref{eq:slope} within $0.033$ for all six $k_2$ and both normalizations (predicted $0.904$, $0.283$, $0$, $-0.119$, $-0.202$, $-0.289$ under mean for $k_2=4$, $6$, $9$, $12$, $16$, $25$); single values of $\alpha$ deviate by up to $0.044$ under mean and $0.088$ under diag` | 0.033, 0.904, 0.283, -0.119, -0.202, -0.289, 0.044, 0.088 | 0.033003, 0.90384, 0.2833, -0.11889, -0.20182, -0.28863, 0.043797, 0.087593 | results/summary.md; Eq. (slope) | yes |
| `At $k_2=9$ it is positive in $35\%$ of these instances, with values from $-0.066$ to $+0.016$` | 35, -0.066, 0.016 | 34.524, -0.065565, 0.015975 | results/summary.md | yes |
| `changes sign at $k_2=4+2\sqrt3\simeq7.46$ instead of $9$` | 7.46 | 7.4641 | 1/lambda_e^g - 1 = 0 | yes |
| `$+0.064$ for the hypergraph and $-0.031$ for the graph` | 0.064, -0.031 | 0.064299, -0.030777 | Eq. (slope) with both bulk edges | yes |
| `At $k_2=8$ all $32$ hypergraphs are superdiffusive under both normalizations ($\sup_s\zeta=0.003$ to $0.005$ under mean and $0.14$ to $0.24$ under diag), and none of the $32$ graphs is under mean: their endpoint slopes are $-0.040$ to $-0.023$, against $+0.050$ to $+0.070$ for the hypergraphs` | 32, 32, 0.003, 0.005, 0.14, 0.24, 32, -0.040, -0.023, 0.050, 0.070 | 32, 32, 0.0029569, 0.005392, 0.14013, 0.24407, 32, -0.03955, -0.023249, 0.049882, 0.069891 | phase1/raw/surrogate.csv, phase1/surrogate.csv | yes |
| `lies within $0.006$ of the predicted edge in every instance of both ensembles, and the mean slopes lie within $0.007$ of the predictions` | <0.006, <0.007 | 0.0053189, 0.0064181 | phase1/raw/surrogate.csv, phase1/surrogate.csv | yes |
| `$13$ of the $32$ hypergraphs pass, with suprema below $10^{-4}$` | 13, 32, <1 | 13, 32, 0.8284 | phase1/raw/surrogate.csv, phase1/surrogate.csv | yes |
| `grows from $0.02$--$0.12$ at $p=0$ to $1$ at $p=0.5$` | 0.02, 0.12, 0.5 | 0.01876, 0.12297, 0.5 | results/misaligned_fits.csv | yes |
| `$1.56$ to $1.66$ at $\alpha=0.7$, $2.27$ to $2.38$ at $0.8$, $3.65$ to $3.85$ at $0.9$ and $6.71$ to $6.92$ at $0.98$ (coefficient of determination $0.91$ to $0.96$). At $p=0.5$, $\sup_sR$ reaches $1.85$ to $7.69$` | 1.56, 1.66, 0.7, 2.27, 2.38, 0.8, 3.65, 3.85, 0.9, 6.71, 6.92, 0.98, 0.91, 0.96, 0.5, 1.85, 7.69 | 1.5607, 1.656, 0.7, 2.2736, 2.3829, 0.8, 3.6483, 3.8548, 0.9, 6.7052, 6.9231, 0.98, 0.91163, 0.95763, 0.5, 1.8492, 7.6879 | results/misaligned_fits.csv | yes |
| `$p=0.05$ on at $\alpha=0.9$ and $0.98$, from $p=0.10$ at $\alpha=0.8$, and from $p=0.15$ ($k_2=6$, $12$; $3$ of $8$ at $p=0.10$ for $k_2=6$) or $p=0.20$ ($k_2=25$) at $\alpha=0.7$` | 0.05, 0.05, 0.9, 0.98, 0.10, 0.8, 0.15, 0.15, 3, 0.10, 0.20, 0.7 | 0.05, 0.05, 0.9, 0.98, 0.1, 0.8, 0.15, 0.15, 3, 0.1, 0.2, 0.7 | results/misaligned_fits.csv | yes |
| `At $p=0.5$, $\sup_s\zeta$ is $0.31$ to $6.22$ under the mean normalization and $0.92$ to $4.59$ under diag; at $\alpha=0.9$, $k_2=12$ it is $2.52$ (mean) and $4.34$ (diag), with $\sup_sR=4.49$` | 0.5, 0.31, 6.22, 0.92, 4.59, 0.9, 2.52, 4.34, 4.49 | 0.5, 0.31426, 6.2194, 0.9244, 4.5947, 0.9, 2.5244, 4.3438, 4.4926 | results/misaligned_fits.csv | yes |
| `(coefficient of determination $0.91$ to $0.95$, and $0.81$ to $0.83$ for the weak $(10,5)$), with a slope that depends on the pairwise layer: from $0.75$ to $0.95$ at $(10,5)$ and $1.25$ to $1.63$ at $(10,7)$ up to $2.34$ to $3.75$ at $(20,18)$, against $2.31$ and $3.70$ at $(10,9)$` | 0.91, 0.95, 0.81, 0.83, 0.75, 0.95, 1.25, 1.63, 2.34, 3.75, 2.31, 3.70 | 0.91351, 0.95289, 0.8125, 0.83493, 0.75357, 0.95357, 1.2489, 1.6335, 2.3422, 3.747, 2.3132, 3.6978 | results/robust_misaligned.csv, misaligned_fits.csv | yes |
| `realizations are superdiffusive under both normalizations from $p=0.10$` | 0.10 | 0.1 | results/raw/robust_mis.csv | yes |
| `$N\in\{996,2004\}$, 4608 instances` | 4608 | 4608 | results/summary.md | yes |
| `from $0.30$ to $0.62$--$0.76$ for Poisson and heavier tails` | 0.30, 0.30, 0.62, 0.76 | 0.29509, 0.29677, 0.62022, 0.75778 | axis3/alpha_c.csv | yes |
| `(with the degrees of its own layer) below $0.5$. Under mean normalization a fraction $0.62$ to $0.76$ of the instances on the $\alpha$ grid is peripheral` | 0.5, 0.62, 0.76 | 0.5, 0.61905, 0.76191 | results/hetero_peripheral.csv | yes |
| `In all 4608 instances the zero mode holds to $7\times10^{-16}$ and $R_N$ is non-negative (smallest value $-2\times10^{-16}$)` | 4608, 7, -2 | 4608, 6.7381, -2.2204 | results/summary.md | yes |
| `in $2.6\%$ of the instances, all with independent degrees` | 2.6 | 2.6476 | results/summary.md | yes |
| `at dispersion $1.0$ a fraction $0.19$ to $0.27$ (rank-matched) or $0.14$ to $0.24$ (independent) still is` | 1.0, 0.19, 0.27, 0.14, 0.24 | 1, 0.19048, 0.27381, 0.1369, 0.24405 | results/hetero_peripheral.csv | yes |
| `$\Delta R_N$ is $0.86$ to $0.90$ for homogeneous degrees, $0.81$ to $0.88$ for the rank-matched families and $0.67$ to $0.84$ for independent ones` | 0.86, 0.90, 0.81, 0.88, 0.67, 0.84 | 0.85524, 0.90277, 0.80765, 0.88498, 0.66861, 0.83524 | results/hetero_contrast.csv | yes |
| `it is $4.58$ to $4.67$ at $p=0.5$, against $4.50$ for homogeneous degrees and $1.5$ to $2.4$ under mean normalization for the Poisson and negative-binomial families. Independent layer degrees reach $3.80$` | 4.58, 4.67, 0.5, 4.50, 1.5, 2.4, 3.80 | 4.5806, 4.6676, 0.5, 4.4985, 1.5017, 2.3504, 3.8018 | results/hetero_partB.csv | yes |
| `from $0.89$ at $k_2=4$ to $0.05$ at $k_2=25$, and positive in all $344$ instances with $\alpha\le\alpha_c$` | 0.89, 0.05, 344 | 0.88787, 0.054212, 344 | phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv | yes |
| `($0.98$ to $1.01$ in eight instances we checked` | 0.98, 1.01 | 0.98329, 1.0135 | phase1/eigenratio_rq_check.csv | yes |
| `it reappears, at $0.02$ to $0.16$, where the layer gaps nearly cross ($\alpha=0.9$)` | 0.02, 0.16, 0.9 | 0.018145, 0.16486, 0.9 | phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv | yes |
| `from $1.7$ to $3.0$ at $\alpha=0$ to $12.6$ to $16.1$ at $\alpha=0.9$` | 1.7, 3.0, 12.6, 16.1, 0.9 | 1.6934, 2.9824, 12.646, 16.083, 0.9 | phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv | yes |
| `$\min_tQ$ is $2.4$ to $3.0$ for every $\alpha$ and $k_2$, close to the values for an unstructured triadic layer, against $4.4$ to $18.3$ at $p=0$; there $G=0.84$ to $5.6$` | 2.4, 3.0, 4.4, 18.3, 0.84, 5.6 | 2.3634, 2.987, 4.3514, 18.288, 0.83741, 5.6003 | phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv | yes |
| `$\lambda_2$ is $1.3$ to $7.1$ times its value at $p=0$, while $\lambda_N$ changes by a factor $0.67$ to $1.15$` | 1.3, 7.1, 0.67, 1.15 | 1.3159, 7.085, 0.67426, 1.1486 | phase1/eigenratio_shared.csv, eigenratio_misaligned.csv, raw/eigen.csv | yes |
| `one weighted setting of each workplace dataset ($N=54$ and $172$)` | 54, 172 | 54, 172 | results/empirical_scan.csv | yes |
| `both Fiedler vectors lie $97$--$98\%$ in the span of the class indicators, $\sin^2\theta=0.045$, $\sup_sR=0.057$` | 97, 98, 0.045, 0.057 | 97.198, 97.724, 0.044567, 0.056731 | pilot_axis2/realdata_highschool.csv, results/empirical_scan.csv | yes |
| `$\sup_s\zeta=0.277$ (mean) and $0.053$ (diag) on a non-peripheral Fiedler pair` | 0.277, 0.053 | 0.27696, 0.053494 | results/empirical_scan.csv | yes |
| `with $\sup_sR=0.447$` | 0.447 | 0.44717 | results/empirical_scan.csv | yes |
| `(pairwise Louvain $Q=0.72$, triadic $Q=0.82$, normalized mutual information $0.78$)` | 0.72, 0.82, 0.78 | 0.71669, 0.81568, 0.78011 | realdata_inspect/science-gallery_k2ge3.json | yes |
| `$\sin^2\theta=0.68$, the sign table` | 0.68 | 0.6844 | results/empirical_scan.csv | yes |
| `$\sup_s\zeta_N=0$, attained at the pairwise end, with $\sup_sR_N=0.219$. With multiplicities as weights the same core is superdiffusive under all three operators ($\sup_s\zeta_N=0.147$)` | 0.219, 0.147 | 0.21927, 0.14661 | results/empirical_scan.csv | yes |
| `Both happen: $\sup_sR=1.75\pm0.13$ against $0.447$ observed ($R_N$: $0.81\pm0.04$ against $0.219$), and $\sup_s\zeta$ under diag exceeds the observed value in $88$ of $100$ samples` | 1.75, 0.13, 0.447, 0.81, 0.04, 0.219, 88, 100 | 1.7452, 0.12821, 0.44717, 0.81325, 0.041169, 0.21927, 88, 100 | results/empirical_null_stats.csv | yes |
| `it does ($0.22\pm0.06$; the observed value is $3.8$ standard deviations above), under $N(s)$ it does not ($R_N=0.281\pm0.018$, above the observed $0.219$)` | 0.22, 0.06, 3.8, 0.281, 0.018, 0.219 | 0.22185, 0.059924, 3.7601, 0.28125, 0.018271, 0.21927 | results/empirical_null_stats.csv | yes |
| `($0.018\pm0.026$ and $0.020\pm0.030$)` | 0.018, 0.026, 0.020, 0.030 | 0.017566, 0.026395, 0.019881, 0.029802 | results/empirical_null_stats.csv | yes |
| `($\sup_s\zeta_N=0.15\pm0.02$ and $0.27\pm0.02$ against $0$)` | 0.15, 0.02, 0.27, 0.02 | 0.15023, 0.024421, 0.26781, 0.018078 | results/empirical_null_stats.csv | yes |
| `gives speed-ups of $17$ to $39$ under every operator` | 17, 39 | 17.466, 38.89 | results/empirical_null_stats.csv | yes |
| `($\sup_sR\le11.6$ against $0.447$)` | 11.6, 0.447 | 11.622, 0.44717 | results/empirical_ritz.csv | yes |
| `bound $\sup_sR$ by $0.513$, and the same four modes restricted to the three occupied sign cells (twelve dimensions out of $218$) by $0.474$` | 0.513, 218, 0.474 | 0.51287, 218, 0.47392 | results/empirical_ritz.csv | yes |
| `($31$ of $31$, $10$ of $10$ and one further node on the $v_A$ side; $41$ of $41$, $21$ of $33$ and one further node on the $v_B$ side)` | 31, 31, 10, 10, 41, 41, 21, 33 | 31, 31, 10, 10, 41, 41, 21, 33 | realdata_inspect/science-gallery_k2ge3.json | yes |
| `a median $\sin^2\theta$ above the value $0.26$ of the earlier data (P2)` | 0.26 | 0.25906 | phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv | yes |
| `raises $\sup_sR$ in at least $90\%$ of samples wherever the unweighted core has such a pair with $\sin^2\theta<0.5$ (P3)` | 90, 0.5 | 90, 0.5 | docs/phase2/PREREGISTRATION.md | yes |
| `above with $\sin^2\theta<0.5$` | 0.5 | 0.5 | docs/phase2/PREREGISTRATION.md | yes |
| `None of the $16$ new settings has a non-peripheral Fiedler pair on the mean-normalized layers: the smaller participation number of the two Fiedler vectors is $1.0$ to $15.6$, and the smaller degree mass at most $0.29$` | 16, 1.0, 15.6, 0.29 | 16, 1.0073, 15.567, 0.29386 | phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv | yes |
| `raises $\sup_sR$ in every one of the $99$ or $100$ samples` | 99, 100 | 99, 100 | phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv | yes |
| `the weighted science-gallery core ($\sin^2\theta=0.79$) is the one weighted setting whose $\sup_s\zeta$ is reached by at most $1\%$ of the null samples under both normalizations, in all four weighted nulls; for the other three, $20\%$ to $100\%$ of the samples reach it under the mean normalization and $72\%$ to $100\%$ under diag` | 0.79, 1, 20, 100, 72, 100 | 0.79261, 1, 20, 100, 72, 100 | phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv | yes |
| `Over these nine, the Spearman correlation between $\sin^2\theta$ and $\sup_sR_N$ is $0.85$ and the median $\sin^2\theta$ is $0.18$, against $0.55$ and $0.19$ over the $28$ such settings` | 0.85, 0.18, 0.55, 0.19, 28 | 0.85, 0.18035, 0.55476, 0.18915, 28 | phase2/scan_new.csv, weighted_summary.csv; results/empirical_scan.csv | yes |
| `For triangles it lies $0$ to $0.017$ below Eq.~\eqref{eq:alphac} for the six values of $k_2$` | 0, 0.017 | 1.5044e-13, 0.016772 | hosync.probes.threshold.alpha_c_split | yes |
| `for triangles is $0.007$ to $0.020$ above $\alpha_c$ for the six values of $k_2$ we use` | 0.007, 0.020 | 0.0073524, 0.020496 | hosync.probes.threshold.half_overlap_alpha | yes |

## Parameters (inputs, not results)

| Fragment | Numbers | Reason |
|---|---|---|
| `$\alpha$ within $\pm0.10$ of $\alpha_c$ in steps of $0.02$, and from $\alpha_c-0.04$ to $\alpha_c+0.06$ in steps of $0.005$` | 0.10, 0.02, 0.04, 0.06, 0.005 | design value of a run (grid, sample size or parameter) |
| `$\alpha$ from $\alpha_c-0.10$ to $\alpha_c+0.10$, in steps of $0.005$ from $\alpha_c-0.04$ to $\alpha_c+0.05$` | 0.10, 0.10, 0.005, 0.04, 0.05 | design value of a run (grid, sample size or parameter) |
| `$\alpha$ from $\alpha_c-0.06$ to $\alpha_c+0.06$ in steps of $0.01$` | 0.06, 0.06, 0.01 | design value of a run (grid, sample size or parameter) |
| `within $0.004$ from $\alpha_c+0.02$ to $\alpha_c+0.06$` | 0.02, 0.06 | design value of a run (grid, sample size or parameter) |
| `between $\alpha=0.90$ and $0.98$ the triadic gap falls below the pairwise one` | 0.90, 0.98 | design value of a run (grid, sample size or parameter) |
| `follows the line up to about $1.1\,\alpha_c$ and lies above it from $1.2\,\alpha_c$ on` | 1.1, 1.2 | design value of a run (grid, sample size or parameter) |
| `$\alpha=x\,\alpha_c$ with $x=0,0.2,\dots,1$, and $\alpha=0.98$` | 0.2, 0.98 | design value of a run (grid, sample size or parameter) |
| `$\alpha\le0.9\,\alpha_c$` | 0.9 | design value of a run (grid, sample size or parameter) |
| `$\alpha\in\{0.7,0.8,0.9,0.98\}$, $k_2\in\{6,12,25\}$ and $p=0,0.05,\dots,0.5$` | 0.7, 0.8, 0.9, 0.98, 0.05, 0.5 | design value of a run (grid, sample size or parameter) |
| `The grid step in $p$ is $0.05$, so each onset lies within $0.05$ below the value quoted` | 0.05, 0.05 | design value of a run (grid, sample size or parameter) |
| `$\alpha\in\{0.8,0.9\}$, $4$ realizations` | 0.8, 0.9 | design value of a run (grid, sample size or parameter) |
| `grid step $0.05$` | 0.05 | design value of a run (grid, sample size or parameter) |
| `The vertical axis is linear below $0.01$ and logarithmic above` | 0.01 | plotting choice |
| `the vertical axis is linear below $0.3$ and logarithmic` | 0.3 | plotting choice |
| `negative-binomial (dispersion $0.5$ and $1.0$)` | 0.5, 1.0 | design value of a run (grid, sample size or parameter) |
| `and negative binomial $1.0$ with independent layer degrees` | 1.0 | design value of a run (grid, sample size or parameter) |
| `and at $\alpha=0.98$ the pairwise end has the smaller ratio` | 0.98 | design value of a run (grid, sample size or parameter) |
| `$\bar k_1=10$ with $90\%$ of pairwise stubs in-block` | 90 | design value of a run (grid, sample size or parameter) |
| `($21$ values of $\alpha$ from $0$ to $0.98$` | 0.98 | design value of a run (grid, sample size or parameter) |
| `$\alpha=0.9$, $\bar k_2=12$, $N=2004$` | 0.9 | design value of a run (grid, sample size or parameter) |
| `(measured at $\alpha=0.9$, $\bar k_2=12$, $p\in\{0,0.05,0.1,0.2,0.3,0.5\}$` | 0.9, 0.05, 0.1, 0.2, 0.3, 0.5 | design value of a run (grid, sample size or parameter) |
| `in every realization with $p\ge0.05$ for every degree family` | 0.05 | design value of a run (grid, sample size or parameter) |
| `uniform, Poisson and dispersion-$0.5$ families` | 0.5 | design value of a run (grid, sample size or parameter) |
| `degree mass $\sum_iv_i^2k_i/\bar k$ (with the degrees of its own layer) below $0.5$` | 0.5 | definition of the peripheral screen |
| `Every realization has $G>0$ from $p=0.05$` | 0.05 | design value of a run (grid, sample size or parameter) |
| `$p=0.5$, $\min_tQ$ is` | 0.5 | design value of a run (grid, sample size or parameter) |
| `$\alpha\le\alpha_c-0.05$). Write` | 0.05 | design value of a run (grid, sample size or parameter) |

96 traced fragments, 399 numbers, 0 failing; 0 decimal numbers or percentages not covered.
