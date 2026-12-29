# PR #8 review: score-based alpha-precision and beta-recall (`score_alpha_beta.py`)

Date: 2026-12-28. Branch `score/alpha-beta-estimators` at commit 764968c, compared with `main` (c6697e0).

PR #8 adds two files and changes nothing else:

- `tim_utils/syn_data/score_alpha_beta.py` (the module)
- `tests/test_score_alpha_beta.py` (48 tests)

This document describes what the PR does and the beta-recall findings that came after it. It is a technical write-up, not a merge decision.

Sources. Every number below comes from one of these. Where two sources overlap, they were checked against each other.

| short name | source |
|---|---|
| module, tests | `tim_utils/syn_data/score_alpha_beta.py`, `tests/test_score_alpha_beta.py` |
| notes | implementation notes for this module |
| PR body | the description of PR #8 |
| follow-up | the Dec 28 shrinkage and density follow-up |
| alpha review | `docs/reviews/2026-12-28-alpha-precision-review.md` on PR #7 |
| local-check run | the separate experiment that added the paper's local check |
| 5-seed original | the five-seed rerun of the original tim_utils beta-recall |

What I re-ran for this review:
- The new test file: 48 passed.
- The full suite: 92 passed, 2 warnings. This matches the notes.
- I did not re-run any benchmark. The benchmark numbers are taken from the files above.

## Summary

- **What it computes.** The module gives alpha-precision and the paper's beta-recall from score-based support estimates, with no embedding network and no torch.
  - Beta-recall is the alpha-precision procedure with real and synthetic swapped, so alpha(X, Y) == beta_recall(Y, X) exactly.
  - The default estimator is Ledoit-Wolf Mahalanobis distance with leave-one-out scoring.
  - GMM and KDE estimators are optional.
  - Nearest-neighbor beta-coverage is available but off by default.
- **Collapse to a single point is caught.** On 4D Gaussians all three estimators give Delta beta-recall of about -0.03 for collapsed samples, against about 0.94 for a good sample. -0.03 is the lowest value Delta can take on 30 levels.
- **Collapse onto 10 points spread across the support is only weakly penalized in 1 to 4 dimensions** by the default estimator: 0.59 to 0.79, against 0.93 to 0.97 for good samples. It does drop to about 0 on wine (d = 13) and breast cancer (d = 30).
- **The original implementations share this blind spot.** No estimator compared here penalizes the 10-point sample strongly on all six benchmarks.
  - Five-seed reruns of the original tim_utils code: its nearest-neighbor beta-recall scores the 10-point sample between 0.28 and 0.66 on every benchmark.
  - Its one-class beta-recall catches only the two 4D cases.
- **A separate experiment added the paper's local nearest-neighbor check** to PR #8's default beta-recall. It is not part of PR #8.
  - It strongly lowered the 4D 10-point score (0.59 to 0.09) and left good samples nearly unchanged.
  - It also cut decorrelated wine (0.87 to 0.41) and decorrelated breast cancer (0.68 to -0.02), and penalized wide samples less in 1 to 4 dimensions.

---

## 1. What the module computes

### One primitive, used in both directions

`score_support(support, query, estimator)` does four things:
1. Standardizes both samples with the **support** sample's mean and standard deviation.
2. Fits a score model ("outlyingness"; higher = more outlying) on the support only.
3. Scores the support rows leave-one-out where the estimator allows it.
4. Scores the query rows under the fit on all support rows.

The coverage curve is C(q) = mean_j [ s(query_j) <= quantile_q(support scores) ], using numpy's default linear quantile.

| | support (model fitted on, standardized with) | query | curve |
|---|---|---|---|
| alpha-precision P(alpha) | real | synthetic | fraction of synthetic rows inside the real alpha-support |
| beta-recall R(beta) (paper's definition) | synthetic | real | fraction of real rows inside the synthetic beta-support |

Both directions call the same function with the arguments swapped. The beta direction standardizes with **synthetic** statistics, so the estimate of the synthetic support depends on the synthetic sample alone. This choice matters, because the Ledoit-Wolf target, the KDE's isotropic kernel and the GMM's `reg_covar` are not invariant to per-feature rescaling. The result is exact symmetry: `alpha_precision(real=X, synthetic=Y) == beta_recall(real=Y, synthetic=X)` bit for bit. `test_symmetry_alpha_equals_swapped_beta` tests this for all three estimators.

The integrated score follows the existing tim_utils files. With `alphas = linspace(0, 1, n_steps)` and `n_steps = 30` by default:

    Delta = 1 - 2 * sum_k |alphas[k] - curve[k]| * (alphas[1] - alphas[0])

Delta is 1 for a curve on the diagonal and penalizes deviation in either direction. With 30 levels, a curve that is 0 everywhere gives 1 - 30/29 = **-0.034**. That is why fully failing cases below sit at about -0.03 rather than 0.

### Estimators

| `estimator` | score | support rows scored | notes |
|---|---|---|---|
| `"mahalanobis"` (default) | Mahalanobis distance under sklearn `LedoitWolf` (target (trace/d) * I) on standardized data | leave-one-out: mean, covariance and Ledoit-Wolf intensity refitted without the row | Closed-form rank-one downdates, vectorized, O(n d^3), no Python loop over n. The tests check it against sklearn refits. This is the follow-up's SHRINK-LW-LOO and reproduces its alpha numbers exactly. |
| `"gmm"` | -log density of a full-covariance Gaussian mixture, K = 1..`k_max` (4) by BIC, `reg_covar` 1e-3, `n_init` 3, `random_state` 0 | in-sample | Rows are sorted before fitting, so the result does not depend on row order or on which role the sample plays. Intended for low-dimensional multimodal data. |
| `"kde"` | -log density of an isotropic Gaussian KDE, Scott bandwidth h = n^(-1/(d+4)) | leave-one-out (self term dropped, normalized by n - 1) | Issues a `UserWarning` at d >= 8. Intended for low-dimensional multimodal data. |

### Beta-coverage (optional, off by default)

`beta_coverage=True` adds `beta_coverage_curve` / `Delta_coverage_beta`. This is the nearest-neighbor construction that the existing tim_utils files call "beta", with the synthetic-model score in place of the embedding distance to the center. A real point counts at level beta when both of these hold:
1. Its nearest synthetic point is closer to it than its nearest other real point.
2. That synthetic point's score is below the beta-quantile of the nearest-synthetic scores.

It is local, not symmetric, and not the paper's beta-recall. It is off by default because the local test holds for only about half of the real points when n_syn = n_real. Good samples therefore score only about 0.44 to 0.49 on every benchmark, and they are not separated from narrow ones (0.34 to 0.53) (notes). This matches the 0.19 to 0.51 range that the alpha review's E6 found for the existing files.

### Other properties

- **No embedding network.** The module uses only numpy, scipy and scikit-learn. `test_module_does_not_import_torch` checks that torch is never imported.
- **Inputs.** Numpy arrays or DataFrames are accepted; DataFrame columns are aligned by name. These inputs are rejected with a clear `ValueError`:
  - 1-D input
  - NaN or inf values
  - non-numeric columns
  - fewer than 3 rows
- **Constant columns.** With `constant_columns="strict"` (the default), a query row that differs from a column constant in the support gets score +inf. `"ignore"` drops such columns.
- **Not registered in the lazy exports.** The module is not added to `syn_data/__init__.py` / `__init__.pyi`. Import it as `from tim_utils.syn_data.score_alpha_beta import compute_score_alpha_beta`.
- **Tests.** The 48 tests cover:
  - behavior on good, narrow, wide, shifted, decorrelated, mode-dropping and fully collapsed samples
  - row-order and affine invariance, and the exact symmetry
  - agreement with the follow-up's stored seed-0 numbers
  - the vectorized leave-one-out against sklearn refits
  - KDE leave-one-out and its high-d warning
  - GMM determinism, constant columns and input validation

---

## 2. Collapse to a single point: caught

The 5-seed original file records an earlier check on 4D Gaussians, run on PR #8:

| synthetic sample | mahalanobis | gmm | kde |
|---|---|---|---|
| one point repeated exactly | about -0.03 | about -0.03 | about -0.03 |
| same point + 1e-6 noise | about -0.03 | about -0.03 | about -0.03 |
| same point + 0.05 sd noise | about -0.03 | about -0.03 | about -0.03 |

The good sample on the same 4D Gaussians scored about 0.94. The source gives this one value and does not break it out by estimator.

Collapsed samples get about -0.03 under every estimator, which is the floor of Delta on 30 levels (section 1): almost no real point falls inside the synthetic beta-support at any level. For the exact repeat the mechanism is the constant-column rule. Every column of the synthetic sample is constant, so the support scores are all 0 and no real row matches. `test_fully_collapsed_synthetic_has_zero_beta_recall` checks this case: beta-recall curve <= 1/n_real everywhere, Delta < 0.05, zero features used.

The "current" column of the local-check run is consistent with this on every benchmark. Its single-point variant gives -0.03 everywhere, except -0.01 on wine.

---

## 3. Collapse onto 10 points spread across the support: weakly penalized in low dimensions

The variant "collapsed10" comes from the Dec 28 review benchmarks: 10 points drawn from the generator, each repeated to fill n rows, plus 0.05 sd noise. The 10 points are spread across the real support.

PR #8 default (Mahalanobis) Delta beta-recall, five-seed means ("ours" column of the 5-seed original file):

| dataset | d | good | collapsed10 |
|---|---|---|---|
| g1_mu0 (1D Gaussian) | 1 | 0.961 | 0.786 |
| g4_iso (4D isotropic Gaussian) | 4 | 0.967 | 0.590 |
| g4_corr (4D correlated Gaussian) | 4 | 0.966 | 0.605 |
| bimodal (1D two-mode toy) | 1 | 0.935 | 0.739 |
| wine | 13 | 0.886 | -0.019 |
| breast cancer | 30 | 0.836 | -0.034 |

These agree to two decimals with the beta-recall table in the notes and with the "current" column of the local-check run.

- **In 1 to 4 dimensions, collapse costs only 0.18 to 0.38 of Delta** (0.59 to 0.79, against 0.93 to 0.97 for good). The Mahalanobis estimator describes the synthetic support by its mean and Ledoit-Wolf covariance only. Ten points spread across the support, with a little noise, have about the right mean and overall spread. Their ellipsoidal level sets therefore look much like those of a good sample, and real points fall inside them at nearly the right rates. A global score of this kind cannot see that the synthetic mass is concentrated on 10 small clusters.
- **On wine and breast cancer it is caught** (about 0). In 13 and 30 dimensions, 10 points cannot span the space: the synthetic sample has almost no spread outside the subspace of its 10 points, so real points fall outside its level sets.

The optional estimators do better in low dimensions, but not fully in 1D (notes):
- GMM and KDE catch collapsed10 at d = 4 (-0.03 to 0.00).
- They only partly catch it in 1D (0.32 to 0.58).
- On the bimodal toy, collapsed10 scores 0.45 under GMM and 0.58 under KDE.

The PR body's caveat says "GMM and KDE catch that in low dimensions". That is accurate for d = 4 but overstates the 1D results.

Alpha-precision is not expected to penalize this case much, since the collapsed points lie inside the real support. Its collapsed10 Delta under the default estimator is 0.70 to 0.82 (notes).

---

## 4. Is the 10-point blind spot specific to this approach? No

The 5-seed original file reruns the **original tim_utils implementation** (`compute_metrics` on the PR #7 branch) on the same Dec 28 benchmarks. It uses five seeds, 30 levels and the same Delta formula. The columns are:
- **ours**: PR #8 default Mahalanobis beta-recall (`Delta_recall_beta`)
- **knn**: the original nearest-neighbor beta-recall, `compute_metrics(..., embed_synthetic=False)`, the paper's Eq. 9 estimator
- **oc**: the original one-class beta-recall, `compute_metrics(..., embed_synthetic=True)`

Delta beta-recall, five-seed means. Lower is better on collapsed10; the lowest value in each collapsed10 row is in bold.

| dataset | good: ours | good: knn | good: oc | collapsed10: ours | collapsed10: knn | collapsed10: oc |
|---|---|---|---|---|---|---|
| g1_mu0 | 0.961 | 0.949 | 0.960 | 0.786 | **0.640** | 0.723 |
| g4_iso | 0.967 | 0.948 | 0.947 | 0.590 | 0.446 | **0.117** |
| g4_corr | 0.966 | 0.933 | 0.953 | 0.605 | 0.664 | **0.151** |
| bimodal | 0.935 | 0.923 | 0.940 | 0.739 | **0.658** | 0.697 |
| wine | 0.886 | 0.900 | 0.878 | **-0.019** | 0.496 | 0.660 |
| breast cancer | 0.836 | 0.801 | 0.922 | **-0.034** | 0.276 | 0.667 |

All three score good samples similarly (0.80 to 0.97), so the collapsed10 rows compare like with like.

- **Original nearest-neighbor beta-recall.**
  - Lower than ours on 1D (0.640 vs 0.786), 4D isotropic (0.446 vs 0.590) and the two-mode toy (0.658 vs 0.739). Those scores are still 0.45 to 0.66, which is also only a weak penalty.
  - Slightly higher than ours on the correlated 4D Gaussian (0.664 vs 0.605).
  - On wine and breast cancer ours is about 0, while the nearest-neighbor version scores 0.496 and 0.276.
- **Original one-class beta-recall.**
  - It catches the two 4D cases (0.117 and 0.151).
  - It does not catch 1D (0.723), the two-mode toy (0.697), wine (0.660) or breast cancer (0.667).
- **No single estimator catches collapsed10 everywhere.** The lowest score comes from a different estimator in different settings:
  - one-class on 4D
  - PR #8 on wine and breast cancer
  - nearest-neighbor on 1D and the two-mode toy, though weakly

The weak penalty in low dimensions is therefore shared with the original implementations, not something PR #8 introduces. PR #8's default is the only one of the three that catches it in 13 and 30 dimensions.

---

## 5. Separate experiment: adding the paper's local check to PR #8's beta-recall

**This change is not part of PR #8.** It comes from a separate evening experiment (local-check run). The run has three columns:
- **current**: PR #8 default Mahalanobis beta-recall.
- **combined**: the same beta-recall with the original paper's local nearest-neighbor check added.
- **paper**: a third column whose computation I could not confirm. The script that produced the file was not kept. Its good-sample values (g4_iso 0.62, wine 0.45, breast cancer 0.62) also differ from the original nearest-neighbor good-sample values in section 4 (0.948, 0.900, 0.801). So it is not treated here as the original implementation, and it is not used.

The file does not state the number of seeds. Its "current" column agrees to two decimals with the five-seed PR #8 means in the notes.

### The intended effect: 10-point collapse

| dataset | good: current | good: combined | collapsed10: current | collapsed10: combined |
|---|---|---|---|---|
| g1_mu0 | 0.96 | 0.95 | 0.79 | 0.49 |
| g4_iso | 0.97 | 0.95 | 0.59 | **0.09** |
| g4_corr | 0.97 | 0.96 | 0.61 | **0.10** |
| bimodal | 0.93 | 0.90 | 0.74 | 0.51 |
| wine | 0.89 | 0.90 | -0.02 | -0.02 |
| breast cancer | 0.84 | 0.89 | -0.03 | -0.03 |

- **4D:** the 10-point score falls from 0.59 to 0.09 (isotropic) and from 0.61 to 0.10 (correlated). Good 4D samples move only from 0.97 to 0.95 and 0.96.
- **1D:** the 10-point score falls from 0.79 to 0.49, and on the two-mode toy from 0.74 to 0.51. That is a clearer penalty than before, but still a partial one.
- **Wine and breast cancer:** collapse was already caught and stays caught. Good samples hold or rise (breast cancer 0.84 to 0.89).

### Side effects on other variants

Each cell is current → combined.

| dataset | narrow | wide | shift1sd | decorrelated | memorized | onemode |
|---|---|---|---|---|---|---|
| g1_mu0 | 0.59 → 0.58 | 0.58 → 0.70 | 0.73 → 0.69 | - | 0.99 → 0.99 | - |
| g4_iso | 0.20 → 0.20 | 0.22 → 0.63 | 0.82 → 0.73 | 0.97 → 0.94 | 0.99 → 0.99 | - |
| g4_corr | 0.20 → 0.20 | 0.22 → 0.64 | 0.48 → 0.38 | 0.78 → 0.70 | 0.99 → 0.99 | - |
| bimodal | 0.32 → 0.31 | 0.40 → 0.64 | 0.68 → 0.64 | - | 0.99 → 0.99 | 0.49 → 0.48 |
| wine | 0.06 → 0.06 | 0.02 → 0.05 | 0.88 → 0.80 | **0.87 → 0.41** | 0.84 → 0.85 | - |
| breast cancer | 0.21 → 0.17 | 0.11 → 0.13 | 0.38 → 0.31 | **0.68 → -0.02** | 0.95 → 0.95 | - |

- **Decorrelated real data lose much more beta-recall.** Wine drops from 0.87 to 0.41 and breast cancer from 0.68 to -0.02. The notes treat decorrelation as mainly an alpha-precision failure: a rounder synthetic support still covers the real points, so beta-recall should stay fairly high. `test_decorrelated_sample_detected_by_default` asserts that, for a decorrelated 4D Gaussian, the default estimator's beta-recall stays at least 0.2 above its alpha-precision. The local check reverses that on real data with strongly correlated features. Whether that is wanted depends on how the definition is read; it is a change in behavior, not only an added collapse detector.
- **Wide samples are penalized less in 1 to 4 dimensions**: 4D goes from 0.22 to 0.63 and 0.64, 1D from 0.58 to 0.70, the two-mode toy from 0.40 to 0.64. Under the two-sided Delta, the current estimator penalizes wide samples because R(beta) > beta. The combined curve is closer to the diagonal there.
- **Shifted samples are penalized somewhat more** (0.04 to 0.10 lower everywhere).
- Narrow, memorized, mode-dropping and single-point samples are essentially unchanged.

So the local check closes most of the low-dimensional 10-point gap. In exchange it changes how decorrelated and wide samples score. These effects were seen in one experiment outside the PR's test suite. The PR's tests, documentation and API do not include the combined estimator.

---

## 6. Other caveats already documented for the module

From the module docstring, the notes and the PR body. All of these are already disclosed in the PR.

- **No oracle for beta-recall.** The benchmarks are the review's small ones (5 seeds, n <= 500). The real-data "synthetic" variants are perturbed held-out rows, not generator output. The beta numbers are sanity checks, not accuracy measurements.
- **Near-collinear features (Mahalanobis).** Small independent noise along near-collinear real directions is penalized. Breast-cancer good-sample alpha-precision is 0.80, against 0.94 for a plain distance to the mean. The follow-up traces this to the benchmark's 0.1 sd noise in its good sample (follow-up Table 3). Whether the penalty is wanted is a judgment call.
- **GMM support scores are in-sample.** They are biased at small n and high d: breast-cancer good alpha-precision is 0.22. Its good-sample beta-recall there is 0.76.
- **KDE is for d up to about 4.** At d >= 8, memorized copies score near 0 on alpha-precision, and the artifact mirrors into beta-recall: memorized samples score about 0 on wine and 0.14 on breast cancer. (The notes give the wine value as 0.0 in one place and -0.03 in another.) The module warns at d >= 8.
- **Few synthetic rows.** Beta-recall fits a model on the synthetic sample, so it is unreliable when there are few synthetic rows relative to d, and the estimators can disagree widely (5 rows in d = 10: Mahalanobis 0.93, GMM -0.03). At least 3 rows per sample are required.
- **The strict constant-column rule.** Any deviation beyond `const_tol` (1e-8, relative and absolute) from a column that is constant in the support counts as outside the support. Generators that emit noisy near-constants need `constant_columns="ignore"`.
- **Beta-coverage is badly calibrated** (good samples about 0.44 to 0.49), which is why it is opt-in.
- **Choosing an estimator is up to the user.** The follow-up's "use GMM/KDE when K > 1 and d <= 4" trigger was chosen after seeing the results and is not automated.
- **Import path.** The module is not registered in the `syn_data` lazy exports, so it must be imported from its submodule.

## What this review does not establish

- The section 4 and 5 numbers come from the result files listed above. I did not re-run those experiments, and I could not inspect the code behind the local-check run.
- The local-check run and the 5-seed original rerun are separate experiments, so values are not compared across them here.
- None of the benchmarks has a ground truth for beta-recall, so "weak penalty" and "caught" are relative to the good-sample scores on the same benchmark.
