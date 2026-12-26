Geometric-mean test nRMSE against the clean target (10 seeds)

| Formula | Noise | mlp | mlp_aug | wav | logmul |
|---|---|---|---|---|---|
| gauss | 0.0 | 0.0105 | 0.0118 | 0.0019 | 0.0038 |
| gauss | 0.3 | 0.0319 | 0.0311 | 0.0474 | 0.0300 |
| gauss | 1.0 | 0.0953 | 0.0938 | 0.1916 | 0.0932 |
| relmom | 0.0 | 0.0047 | 0.0076 | 0.0016 | 0.0014 |
| relmom | 0.3 | 0.0200 | 0.0216 | 0.0571 | 0.0229 |
| relmom | 1.0 | 0.0653 | 0.0673 | 0.2272 | 0.0756 |
| coulomb | 0.0 | 0.0033 | 0.0172 | 0.0100 | 0.0038 |
| coulomb | 0.3 | 0.0268 | 0.0291 | 0.0899 | 0.0377 |
| coulomb | 1.0 | 0.0713 | 0.1161 | 0.4355 | 0.1323 |
| planck | 0.0 | 0.0013 | 0.0051 | 0.0021 | 0.0010 |
| planck | 0.3 | 0.0177 | 0.0213 | 0.0461 | 0.0207 |
| planck | 1.0 | 0.0585 | 0.0583 | 0.2170 | 0.0694 |

Confirmatory: does the advantage of A over the MLP shrink by more than 25% from noise 0 to noise 1.0 (Holm over 8 cells)

| Formula | A | R(0) | R(0.3) | R(1.0) [95% CI] | R(1.0)/R(0) [95% CI] | p (raw) | p (Holm) | shrinks > 25%? | A still better at 1.0? |
|---|---|---|---|---|---|---|---|---|---|
| gauss | wav | 0.18 | 1.49 | 2.01 [1.87, 2.16] | 10.88 [9.51, 12.45] | 2.385e-24 | 1.908e-23 | yes | no |
| gauss | logmul | 0.37 | 0.94 | 0.98 [0.89, 1.08] | 2.67 [2.25, 3.17] | 2.596e-10 | 1.558e-09 | yes | no |
| relmom | wav | 0.34 | 2.85 | 3.48 [3.04, 3.98] | 10.19 [8.34, 12.45] | 1.677e-19 | 1.174e-18 | yes | no |
| relmom | logmul | 0.31 | 1.15 | 1.16 [1.00, 1.34] | 3.76 [2.90, 4.86] | 4.965e-10 | 2.483e-09 | yes | no |
| coulomb | wav | 3.03 | 3.36 | 6.11 [5.33, 6.99] | 2.02 [1.70, 2.39] | 2.637e-06 | 7.91e-06 | yes | no |
| coulomb | logmul | 1.14 | 1.41 | 1.85 [1.60, 2.15] | 1.62 [1.33, 1.99] | 0.006438 | 0.01288 | yes | no |
| planck | wav | 1.59 | 2.61 | 3.71 [3.32, 4.16] | 2.33 [2.06, 2.65] | 1.268e-09 | 5.071e-09 | yes | no |
| planck | logmul | 0.74 | 1.17 | 1.19 [1.04, 1.36] | 1.60 [1.30, 1.97] | 0.01162 | 0.01288 | yes | no |

Cells with a shown shrinkage of more than 25%: 8 of 8. H1 (at least 6 of 8): **supported**

Exploratory (uncorrected): R_A(1.0) with the augmented MLP as baseline, and mlp_aug against mlp

| Formula | wav / mlp_aug at 1.0 | logmul / mlp_aug at 1.0 | mlp_aug / mlp at 0 | mlp_aug / mlp at 1.0 |
|---|---|---|---|---|
| gauss | 2.04 [1.88, 2.22] | 0.99 [0.89, 1.10] | 1.12 [1.01, 1.25] | 0.98 [0.90, 1.07] |
| relmom | 3.38 [2.99, 3.82] | 1.12 [0.98, 1.29] | 1.62 [1.32, 1.99] | 1.03 [0.89, 1.20] |
| coulomb | 3.75 [3.44, 4.09] | 1.14 [1.02, 1.27] | 5.20 [4.61, 5.87] | 1.63 [1.40, 1.89] |
| planck | 3.72 [3.40, 4.08] | 1.19 [1.06, 1.34] | 3.90 [3.54, 4.30] | 1.00 [0.88, 1.13] |
