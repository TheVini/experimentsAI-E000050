# E000050 — Do the Wav-KAN and the log-domain network lose their advantage over an MLP when the training labels are noisy? A label-noise sweep on four closed-form formulas with an augmented MLP control

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000050 |
| Techniques | label-noise sweep, Wav-KAN (Mexican hat), log-domain multiplicative layer, MLP with input-noise augmentation, AdamW, independent tuning draws per cell, interaction test with Holm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered sweep with equal tuning per cell (48 cells, 12 independent trials of 3 tuning seeds each) and 10 final seeds that redraw inputs and noise, tested with an interaction contrast and Holm over 8 cells: all 8 cells show a shrinkage of more than 25% with large effects (R(1.0)/R(0) from 1.60 to 10.9); Shows that the advantage of two structured architectures reverses under label noise: at noise equal to the target standard deviation the Wav-KAN is 2.0 to 6.1 times and the log-domain network up to 1.85 times worse than the MLP on the clean target, which the clean-data experiments of this repository could not show; Includes a regularisation control (input-noise augmented MLP) and weight decay tuned in every arm, so the result is not a one-sided tuning artefact of the baseline; the control is no better than the plain MLP at noise 1.0 (0.98 to 1.63) / − Four smooth closed-form formulas with 2 to 3 inputs, networks of about 4.5k parameters, full-batch AdamW for 1 500 steps without early stopping, one Wav-KAN wavelet, 5 000 training points; the real tabular datasets are not used, so nothing is said about California Housing or Diabetes; The pre-registered ratio rule is satisfied in 3 cells by an already worse ratio and with a very small clean-data error of the denominator (R(0) as low as 0.18), so the interaction ratios (up to 10.9) exaggerate the size of a shrinkage; the direct comparison at noise 1.0 is the more informative number; At noise 1.0 the validation score is dominated by the noise (about 1.00 for every arm, 1 000 points), so tuning is weak there; and without early stopping a network that can fit the noise is penalised, so a Wav-KAN with early stopping or stronger regularisation was not tested; the augmented MLP is one regulariser only |
| Potential benefits | A caution for noisy regression: do not expect the closed-form-formula advantage of a Wav-KAN (and, to a smaller degree, of a log-domain layer) to survive label noise; with noise as large as the signal the plain MLP was better or tied on all four formulas |
| Processing time | 02:47:07 |
| Conclusion | H1 is supported by the pre-registered rule, and the result is stronger than the rule says: label noise does not just shrink the advantage of the Wav-KAN and of the log-domain network over the MLP, it reverses it. The interaction R_A(1.0)/R_A(0) is above 1.25 in all 8 (formula, arm) cells (Holm p between 1e-23 and 0.013; ratios from 1.60 to 10.9), but 3 of those cells had no clean-data advantage to lose (at noise 0 the ratio to the MLP was already above 1 for the Wav-KAN on coulomb, 3.03, and planck, 1.59, and for the log-domain network on coulomb, 1.14), so there the rule is met by a worsening of an already worse ratio. Where the advantage existed at noise 0 (Wav-KAN gauss 0.18 and relmom 0.34; log-domain gauss 0.37, relmom 0.31, planck 0.74), it is gone at noise 0.3 in 4 of 5 cases (ratios 1.49, 2.85, 0.94, 1.15, 1.17) and at noise 1.0 in all 5 (2.01, 3.48, 0.98 [0.89, 1.08], 1.16 [1.00, 1.34], 1.19 [1.04, 1.36]). At noise 1.0 the Wav-KAN has 2.0 to 6.1 times the MLP's test error on the clean target on all four formulas (nRMSE 0.19 to 0.44 against 0.06 to 0.10), and the log-domain network is at best tied with the MLP (gauss 0.98) and otherwise 1.16 to 1.85 times worse; in no cell is a KAN-type arm shown better than the MLP at noise 1.0. The MLP with input-noise augmentation, the pre-registered regularisation control, is not better than the plain MLP at noise 1.0 (ratios 0.98, 1.03, 1.63 and 1.00) and is worse on the clean data, so this control does not explain or remove the effect; weight decay was tuned in every arm. The expectation written before the run (shrinkage in most cells, the log-domain network shrinking most, the Wav-KAN possibly still better at noise 1.0) was right on H1 and wrong on the last point: the Wav-KAN shrinks most and ends worst. No run diverged (480 final runs). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | regression, Kolmogorov-Arnold networks |
| Relevance at conclusion | 2.60 |
| Relevance at last commit | 2.60 |
| DOI (Zenodo) | [10.5281/zenodo.25664435](https://doi.org/10.5281/zenodo.25664435) (all versions); v1.0.0: [10.5281/zenodo.25664436](https://doi.org/10.5281/zenodo.25664436) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000050](https://huggingface.co/datasets/Vigomba/experimentsAI-E000050) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.60 · ERS at last commit: 2.60 · Total processing time: 02:47:07 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000050` before the first tuning run.

## 1. Intention and hypothesis

E000012 and E000026-r2 found that a Wav-KAN beats a parameter-matched MLP on several closed-form formulas, and E000019-r2 that a log-domain multiplicative first layer lowers the error on multiplicative formulas by 22 to 48%. All of those experiments used noise-free targets. Real data are noisy, and a 2026 study reports that the robustness of KANs to noise is implicit regularisation: a weight-decayed or augmented MLP closes the gap [1]; another compares KAN and MLP on noisy functions without quantitative results in the snippet [2]. The searches of 2026-12-26 found no label-noise sweep of KAN-type or product-unit networks on closed-form regression with a regularisation-matched MLP [1, 2, 3]. This experiment sweeps the label-noise level and adds an MLP trained with input-noise augmentation as a regularisation control.

- **Data:** four formulas (as in E000026-r2): `gauss`, `relmom`, `coulomb`, `planck`; inputs scaled to [-1, 1], target standardized with the clean training statistics; 5 000 / 1 000 / 5 000 train / validation / test. **Label noise** (levels fixed now): Gaussian noise with standard deviation 0, 0.3 and 1.0 times the target standard deviation, added to the training and validation targets (fresh noise for every data seed); the **test target is clean**, so test nRMSE measures how well the underlying function is recovered.
- **Arms (4):** `mlp` (2 hidden layers of 64, SiLU, about 4.5k parameters), `mlp_aug` (the same MLP with Gaussian input-noise augmentation at every full-batch step; the augmentation strength is a fifth tuned hyperparameter, log-U[0.01, 0.3] on inputs scaled to [-1, 1]), `wav` (Wav-KAN with the Mexican hat, width matched to the MLP parameter count) and `logmul` (the MLP whose first hidden layer is the log-domain multiplicative layer of E000019). All AdamW, fp32, full batch, 1 500 steps, cosine schedule.
- **Tuning (equal budget per cell):** for every (formula, noise level, arm) 12 independent random-search trials (own random stream; lr log-U[1e-3, 3e-2], weight decay log-U[1e-6, 1e-2], head-initialization multiplier log-U[0.1, 3], 1 - beta2 log-U[1e-3, 0.1]), each trained with the 3 tuning seeds 1000 to 1002 on the tuning data (data seed 777), 1 500 steps, score = mean validation nRMSE against the noisy validation targets. 48 cells × 36 runs = 1 728 tuning runs.
- **Final runs:** 10 seeds per cell, each with a new data draw (new inputs and new noise, data seed 100 + seed), test nRMSE against the clean target; a non-finite result is scored 10.0 and counted; 480 runs.
- **Confirmatory (Holm over 8 cells):** for A in {`wav`, `logmul`} and each formula, R_A(s) = geometric-mean nRMSE of A over that of `mlp` at noise level s; the interaction delta = [ln nRMSE_A(1.0) - ln nRMSE_mlp(1.0)] - [ln nRMSE_A(0) - ln nRMSE_mlp(0)] is tested against ln 1.25 by a one-sided Welch-Satterthwaite test of the weighted sum of four independent group means, that is R_A(1.0)/R_A(0) > 1.25: the advantage shrinks by more than 25%. **H1** = shown in at least 6 of the 8 cells. Reported with it: R_A at 0, 0.3 and 1.0 with 95% intervals and whether A is still better than the MLP at noise 1.0.
- **Exploratory (uncorrected):** the same ratios against `mlp_aug` (is the shrinkage only regularisation?), `mlp_aug` against `mlp`, divergences.
- **Expectation written before the run:** noise as large as the signal puts a floor under all arms, so ratios should move towards 1 and I expect H1 to be supported in most cells, with the log-domain network (whose clean advantage is largest) shrinking most; I expect `mlp_aug` to be better than `mlp` at noise 1.0 and the advantage against `mlp_aug` to be smaller than against `mlp`; whether the Wav-KAN still beats the MLP at noise 1.0 I do not know.
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 200-step test of each (formula, arm) cell at noise 0.3 with one fixed untuned configuration (nRMSE recorded in `logs/runs.jsonl`, not used for any decision); I know the clean-data results of E000012, E000019-r2 and E000026-r2 for these formulas.
- **Literature (two real searches, 2026-12-26):** KAN robustness as implicit regularisation [1], KAN versus MLP on noisy functions [2], product-unit residual networks [3]; none sweeps label noise for Wav-KAN or log-domain layers with a regularisation-matched MLP.

## 2. Methodology

### 2.1 Data
The four formulas are generated in code (no download); the formula, the input ranges and the sizes are in `src/data.py`.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/main.py`): full-batch AdamW, 1 500 steps, cosine schedule to zero, fp32.

### 2.3 Reproduce
```bash
cd experiments/E000050-noise-sweep-formulas
uv sync --frozen && bash scripts/reproduce.sh
```
No download is needed (the formulas are generated).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 480 final runs (10 seeds in each of 48 cells), 0 diverged; 1 728 tuning runs; tuned configurations in `configs/best_*.yaml`. R_A(s) is the ratio of the geometric-mean test nRMSE (against the clean target) of arm A to that of the plain MLP at noise level s; below 1 means A is better.

### 3.1 Test error by cell and the confirmatory interaction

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


**Reading by the pre-registered rule:** the interaction R_A(1.0)/R_A(0) exceeds 1.25 in 8 of 8 cells (Holm p between 1.9e-23 and 0.013), so **H1 is supported** (at least 6 of 8). The rule hides two things that matter for the reading. First, in 3 cells the ratio to the MLP at noise 0 was already above 1 (Wav-KAN on coulomb 3.03 and planck 1.59, log-domain on coulomb 1.14), so there was no advantage to lose and the rule is met by a worsening of an already worse ratio. Second, where there was an advantage at noise 0, it is not just reduced but gone.

### 3.2 Exploratory comparisons (uncorrected)
- Advantage at noise 0 (ratio below 1) in 5 cells: Wav-KAN on gauss 0.18 and relmom 0.34, log-domain on gauss 0.37, relmom 0.31, planck 0.74. At noise 0.3 these are 1.49, 2.85, 0.94, 1.15 and 1.17, and at noise 1.0 they are 2.01, 3.48, 0.98, 1.16 and 1.19: only the log-domain network on gauss keeps a (tied) ratio below 1.
- At noise 1.0 the Wav-KAN has nRMSE 0.19 (gauss), 0.23 (relmom), 0.44 (coulomb) and 0.22 (planck) against 0.095, 0.065, 0.071 and 0.059 for the MLP; the 10 Wav-KAN seeds on coulomb range from 0.405 to 0.466 and the MLP seeds on clean coulomb from 0.003 to 0.004, so the effect is not a few bad seeds.
- The augmented MLP is worse than the plain MLP on clean data on all four formulas (gauss only marginally) (ratios 1.12, 1.62, 5.20, 3.90 at noise 0) and about equal at noise 1.0 (0.98, 1.03, 1.63, 1.00), so it is not a better baseline; against it the Wav-KAN stays 2.0 to 3.8 times worse and the log-domain network 0.99 to 1.19.
- Seconds per run: MLP 2.0, augmented MLP 2.1, log-domain 3.1, Wav-KAN 10.6.
- Tuned validation scores at noise 1.0 are all about 1.00 (noisy validation targets with noise sd 1) and differ between arms by 0.0 to 0.06, so tuning is only weakly informative there; the tuned learning rates at noise 1.0 (0.001 to 0.002) are 5 to 13 times lower than at noise 0.

#### Exploratory and unexpected findings
- The log-domain network is closer to the MLP at high noise than the Wav-KAN (1.0 to 1.9 against 2.0 to 6.1), which fits a model that has fewer free per-edge parameters; this was not tested.
- The size of the interaction ratios (up to 10.9) is mostly the tiny clean-data error of the Wav-KAN on gauss and relmom (0.0019 and 0.0016): the comparison at noise 1.0 is the better summary.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization and, for every seed, a new random draw of the inputs and of the label noise (data seed 100 + seed), so the train / validation / test partition is a new random split of new points for every seed; the tuning seeds vary the initialization only, on the one tuning data set (data seed 777), so the tuned hyperparameters are fit to that draw and that noise.
- **Tuning.** Every (formula, noise level, arm) has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds, so the budget is equal; the `mlp_aug` arm has one more tuned hyperparameter (the augmentation strength) with the same number of trials, which makes its search slightly harder and not easier; with 12 trials the tuned optimum is noisy; the ranges were taken from E000026-r2.
- **Noise model.** Gaussian label noise on the standardized target, independent of the inputs, at three levels (0, 0.3, 1.0) fixed before the runs; heteroscedastic noise, input noise and outliers are not tested.
- **Metric.** nRMSE against the clean test target measures recovery of the function, not prediction of noisy labels; the validation score used for tuning is against noisy targets, so its minimum is shifted by the noise.
- **Threshold.** The 25% shrinkage and the 6-of-8 rule are choices; the ratios are reported with intervals so other thresholds can be read off.
- **Scope.** Four smooth closed-form formulas with 2 to 3 inputs, networks of about 4.5k parameters, full-batch AdamW, one Wav-KAN wavelet (Mexican hat, see E000098), 5 000 training points; the real tabular datasets of E000026-r2 are not used and the result does not transfer to them.
- **Multiple comparisons.** Holm over the 8 confirmatory cells; the `mlp_aug` comparisons are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The ratio rule is met in 3 cells by an already worse ratio and the largest ratios come from a very small denominator; the headline is the comparison at noise 1.0. No early stopping and one regulariser (input noise) only: a Wav-KAN with early stopping or heavy weight decay was not tested, and the validation score at noise 1.0 is nearly uninformative for tuning. The result is for four smooth formulas and 4.5k-parameter networks.

### 3.5 Findings registered
- **F-191 (positive):** label noise reverses the clean-data advantage of the Wav-KAN (ratio to the MLP 0.18 to 3.03 at noise 0, 2.01 to 6.11 at noise 1.0) and of the log-domain network (0.31 to 1.14, then 0.98 to 1.85); interaction shown in 8 of 8 cells.
- **F-192 (null):** the input-noise-augmented MLP is not better than the plain MLP at noise 1.0 (0.98 to 1.63) and is worse on clean data on all four formulas (gauss only marginally).

## 4. Paper draft

**Abstract.** Wavelet KAN and log-domain (product-unit) layers beat a parameter-matched MLP on noise-free closed-form formulas, but real data are noisy and KAN robustness has been attributed to implicit regularisation. We swept Gaussian label noise (0, 0.3 and 1.0 times the target standard deviation) on four formulas, with an MLP, an input-noise-augmented MLP, a Wav-KAN and a log-domain network, each cell tuned with 12 independent trials of 3 seeds and scored on 10 fresh draws against the clean target. The advantage over the MLP shrinks by more than 25% in all 8 pre-registered cells (Holm p <= 0.013), and in fact reverses: at noise 1.0 the Wav-KAN has 2.0 to 6.1 times the MLP's error on every formula and the log-domain network is tied at best (0.98) and otherwise up to 1.85 times worse; the augmented MLP does not help. Scope is four formulas, 4.5k-parameter networks and no early stopping.

**Discussion.** The advantage that structured networks (a wavelet KAN, a log-domain layer) show on noise-free closed-form formulas does not survive label noise in this setup: they fit the noise more than the MLP does, so that on noisy targets the plain MLP was better or tied at noise equal to the signal. An input-noise-augmented MLP is not a better baseline, so the explanation by implicit regularisation of a KAN-like architecture is not supported here (weight decay was tuned in every arm). Early stopping, other regularisers and real tabular data are open.

**Conclusion.** The pre-registered claim (the advantage over the MLP shrinks by more than 25% in at least 6 of 8 cells) is supported in 8 of 8, and at noise 1.0 the advantage is reversed in all of them.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a noise sweep of a known kind in a combination the searches did not find, scored 2.5; E: 10 seeds, four tasks, large effects with Holm p <= 0.013 in 8 of 8 cells and a control arm, but synthetic formulas, small networks, no early stopping and a ratio rule exaggerated in 3 cells, scored 3.5 (anchor 5 needs 2+ datasets); A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a caution for noisy regression drawn from synthetic formulas, scored 1.5; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.5 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·3.0 = 0.625 + 0.875 + 0.450 + 0.125 + 0.225 + 0.300 = 2.600. ERS = **2.60** (N 2.5, E 3.5, R 3.0, T 1.25, A 1.5, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-26 searches (snippet-level) found a classification study that attributes KAN robustness to implicit regularisation and a KAN-versus-MLP study on noisy functions without quantitative results, and product-unit work without noise tests, but no label-noise sweep of wavelet-KAN or log-domain layers with a regularisation-matched MLP on regression formulas: a noise sweep of a known kind in a combination the searches did not find. |
| E evidence | 3.5 | Effects are large and the pre-registered interaction is confirmed in 8 of 8 cells with Holm p <= 0.013 and 10 seeds, with fresh inputs and noise per seed, four tasks and a regularisation control; the evidence is limited to synthetic closed-form formulas with small networks and no early stopping, the ratio rule is met in 3 cells by an already worse ratio, and tuning at noise 1.0 is weak. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 59a0021a); one-command script; the formulas are generated in code (no download); 02:47:07 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on small regression networks; no application. |
| A applicability | 1.5 | A practical caution for choosing wavelet-KAN or log-domain layers for noisy tabular targets (the MLP was better or tied at noise 1.0 on all four formulas), but on synthetic formulas with small networks and without early stopping, so it is a hint for a design, not a validated rule. |
| C timeliness | 3.0 | KAN robustness to noise and implicit regularisation are active topics in the 2026 papers returned by the searches. |

Search queries: "Kolmogorov-Arnold networks robustness to label noise noisy regression compared with MLP implicit regularization"; "product unit networks multiplicative neurons log-domain layer noisy data overfitting regression physics formulas versus MLP".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| E000040 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.60 |
| E000041 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| **E000050 (this)** | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |

- WARN: R: sentence identical to E000038: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Robustness of Kolmogorov-Arnold networks as implicit regularisation in noisy classification (arXiv:2605.29039).
2. KAN versus MLP on Irregular or Noisy Functions (arXiv:2408.07906).
3. Modeling Nonlinear Feature Interactions with Product-Unit Residual Networks (arXiv:2606.06861).
4. E000012, E000019, E000026-r2 (this repository), parents.
