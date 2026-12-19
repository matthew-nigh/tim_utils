# tim_utils vs the official Alaa et al. 2022 implementation

Date: 2026-12-18. tim_utils at PR #7 head (`todo/authenticity-indexing-bug`, 1d21eb0). No repo files were changed.

Abbreviations: **OFF** = official `metrics/evaluation.py`; **TU-old** = `tim_utils/syn_data/alpha_beta_prec_recall.py`; **TU-new** = `tim_utils/syn_data/new_alpha_beta.py`; **SDRI** = `SynDataRealImpact/alpha_beta_prec_recall.py`.

Sources:
- The provided copies in `/workspace/tim-utils-pr7/official-eval/` (only read, never edited).
- The paper text (`alpha-precision-alaa-2022.clean.txt`).
- Extra public files fetched read-only from `github.com/vanderschaarlab/evaluating-generative-models` (main = 093910e, 2023-03-21) into `/tmp/offc_dl/`. They are needed because `main_tabular.py` does not call `evaluation.py` directly. It calls `metrics/combined.py`, which was not among the copies. The files: `metrics/combined.py`, `audit.py`, `metrics/compute_identifiability.py`, plus the GitHub commit history.
- The fetched `evaluation.py` is byte-identical to the provided copy.
- I also grepped vanderschaarlab/synthcity's `eval_statistical.py`, the successor library, for one check.

Scripts: `/tmp/offc_cmp/exp.py` and `e4b.py`, run with the tu-venv.

## Summary

- **TU-new is a verbatim copy of OFF.** Only the imports differ, the global `warnings.simplefilter("ignore")` is dropped (OFF:23-25), the function is renamed, and the TODO is added. **TU-old's `compute_alpha_precision` is the same core**, with three changes: an `n_steps` argument, the centre taken from `real_embedding.c`, and a `try/except`. On the same inputs all three give bit-identical curves, Deltas and authenticity (E1). TU-old's `OneClassLayer` and network code are also copied from the official `representations/`, including the overwritten SoftBoundary loss.
- **The official pipeline embeds the data. TU-old does not.** `combined.compute_metrics` (combined.py:50-57) runs X and Y through the trained one-class net. It then calls OFF with `emb_center = model.c`, which is `ones` (main_tabular.py:513, combined.py:114-115). It also runs a second, non-embedded pass with the centre `mean(X)` (combined.py:116-117). TU-old feeds raw X, Y with the centre `ones` (TU-old:512, :533). That matches neither official pass for alpha-precision. Its `delta_beta` and `authenticity` do equal the official non-embedded `Dcb` and `Daut`, because neither depends on the centre (E1, E2). SDRI's `###TESTING` lines reproduce the official embedded pass.
- **The authenticity bug is in the official code and was never fixed.** OFF:80 is `real_to_real[real_to_synth_args] < real_to_synth`, the same line as TU-old:480 and TU-new:77. `evaluation.py` was last changed on 2021-02-01 (ff8422e). `audit.py:83-85` uses the same mask, then applies it, indexed by real rows, to synthetic rows. synthcity still has the line (`eval_statistical.py:627`). The direction is real-anchored: OFF queries the synthetic NN index with real rows. The code comes from ADS-GAN identifiability (`compute_identifiability.py:62-71`, same "See which one is bigger" comment). Without the stray indexing it equals exactly 1 - identifiability (E3), not the paper's synthetic-anchored definition.
- **The official "beta" is beta-coverage, not the paper's beta-recall.** OFF names it `beta_coverage_curve` / `Delta_coverage_beta` and stores it as `beta_cv` / `Dcb`. It is the same quantity the earlier reviews described. None of the official metric or pipeline files I read implements Eq. 9 with tuned k, or an OC-based recall. TU-old's `compute_beta_recall_kNN/OC` do not come from those files.
- **Recommendation:** to reproduce the official numbers, embed and then call TU-new with `model.c`. Do not try to match official authenticity, because it is order-dependent and wrong. Implement the paper's definition and label the result as differing from the official code. Keep the official name "beta-coverage".

## Official files and the tabular pipeline

| File | Role |
|---|---|
| `metrics/evaluation.py` | **The metric core.** `compute_alpha_precision(real, synth, emb_center)` returns alphas, alpha-precision curve, beta-coverage curve, Delta-alpha, Delta-beta(coverage), authenticity. All three metrics live here |
| `metrics/evaluation_old.py` | Earlier core, not imported by `combined.py`. It uses L1 distances (`:46-47`, `:54`). Its authenticity is a different real-anchored threshold curve (`:57-59`, `:75-82`). It is used only for printing in `audit.py:137` |
| `metrics/combined.py` (fetched) | `compute_metrics(X, Y, which_metric, wd_params, model)`. It loops over `['', '_OC']`. The `''` pass is raw data with centre `mean(X)`. The `'_OC'` pass embeds X, Y with `model` and uses centre `model.c`. Results go into `Dpa`, `Dcb`, `Daut`, `alpha_pc`, `beta_cv`, `auten`, `+_OC` (`:113-127`) |
| `representations/OneClass.py`, `networks.py` | `OneClassLayer`: bias-free ReLU MLP, centre from `hyperparams["center"]`, full-batch AdamW. `networks.py:46` runs `torch.manual_seed(1)` at import |
| `main_tabular.py` | Driver. It needs TensorFlow, `utils`, `generative_models/*`, `audit`, `metrics/*` and the COVID CSV |
| `audit.py` (fetched) | Filters ADS-GAN output by authenticity and precision, reusing the OFF formulas inline |

How the tabular pipeline calls them (`main_tabular.py`):
1. **Data:** MinMax-scaled COVID or breast-cancer data, *including the `target` column* (`:128-150`, `:645`).
2. **Embedding:** `get_OC_model` sets `rep_dim = input_dim` and `center = torch.ones(rep_dim)` (`:510-513`). It fits on all of `orig_data` (`:517`, `:647`). Defaults (`:102-124`): `num_layers=4`, which with `networks.py:104-122` means 4 hidden layers of 32; 1000 epochs; lr 2e-3; weight decay 2e-3; `train_prop=1.0` (no validation split); SoftBoundary with nu=0.01.
3. **Synthetic data:** generator output, with binary columns rounded (`:711-712`).
4. **Metrics:** `compute_metrics(orig, synth, which_metric=[[...,'OC',...],['OC']], model=OC_model)` (`:91`, `:716-718`). This computes the raw pass and the embedded pass. The driver plots only `alpha_pc_OC` (`:720-723`).
5. **Splits:** none. Real data serve both to train the embedding and as the metric reference. This is intended for authenticity (paper App.: "the same original data is used for training").

The paper appendix describes the embedding differently: 3 hidden layers of 32, d_z = 25, an 80/20 split tuned on validation loss, and weight decay 1e-2. The official defaults deviate from the paper as well.

## Side-by-side

| Aspect | Official (`combined` + OFF) | TU-old `compute_metrics` | TU-new `compute_alpha_beta` | SDRI | Paper |
|---|---|---|---|---|---|
| Space | `_OC`: phi(X), phi(Y). `''`: raw | raw (`:533`) | caller's choice | phi(X), phi(Y) | embedded |
| Centre | `_OC`: `model.c` = 1. `''`: mean(X) | `ones(d)` in raw space | caller's | `ones(d)`, embedded | c_r = 1 (tabular) |
| alpha-P | fraction of Y with \|\|y-c\|\| <= alpha-quantile of \|\|x-c\|\| (OFF:40,47,69-70) | same core | same | same | same |
| "beta" | coverage, k = 1, ball radius from matched synth points (OFF:61-64,72) | same | same | same | Eq. 9 recall: nearest synth *inside* B(c_g, r_beta), r_beta over all synth, NND_k with k tuned (about 5) |
| Extra beta | none | `beta_recall` key (kNN-tuned or OC), own code | none | same as TU-old | |
| Authenticity | `real_to_real[real_to_synth_args] < real_to_synth` (OFF:80) | same (`:480`), bare `except` gives `None` | same (`:77`) | same | per synthetic j: nearest real i*; authentic if d(j,i*) > d(i*, D_real minus i*) |
| Delta | `1 - 2*sum\|.\|*(1/(n-1))`, n = 30 (OFF:83-84) | same, n = `steps` | same, n = 30 | same | 1 - 2*integral |
| Net | 4 x 32, 1000 epochs, lr 2e-3, wd 2e-3, rep_dim = d | 2 x 200, 100 epochs, lr 1e-3, wd 1e-2, rep_dim = d (`:492-503`) | n/a | 2 x 200, 20 epochs, 80% split | 3 x 32, d_z = 25, 80/20, wd 1e-2 |
| Seed | `torch.manual_seed(1)` at import (`networks.py:46`) | none | n/a | at import | |

## Answers to the specific questions

**Does the official code use the trained embedding?** Yes, for all three metrics in the `_OC` results (combined.py:50-57, then :119). It also reports the same three metrics without embedding (keys without `_OC`), with centre `mean(X)`, not `ones`. So TU-old's combination of raw data and centre `ones` exists nowhere in the official code. The 12-17 review's B2 is confirmed as a tim_utils drift, and SDRI's fix matches the official pipeline.

**Is the authenticity bug in the official code?** Yes, verbatim (OFF:80). There is no later fix. The file history ends at ff8422e (2021-02-01), repo head 093910e is from 2023, and synthcity's `AlphaPrecision.metrics` still has it at `eval_statistical.py:627`. TU-new's TODO ("inherited from the original authors' code") is therefore **confirmed**. The 12-17 review could not check it.

**Query direction.** OFF builds `nbrs_synth` on the synthetic rows and queries it with the real rows (OFF:53-54). The result is real-anchored, and the mean runs over n_real. The paper (Sec. 4, "Authenticity classifier") anchors on synthetic rows: it queries the real index with each synthetic j and averages over m. The lineage explains the mismatch. ADS-GAN `compute_identifiability` (`:62-71`) is exactly the real-anchored test, `mean(d(r, S) < d(r, R minus r))`, under the same "# See which one is bigger" comment. OFF kept that direction, flipped the inequality and added `[real_to_synth_args]`. So:
- dropping the index gives 1 - identifiability, which E3 matches in every case. That is a defined quantity but not the paper's;
- the fix that matches the paper swaps the query direction (the 12-17 and 12-18 reviews were right);
- `evaluation_old.py:57-59` was also real-anchored. No official version implements the paper's synthetic-anchored test.

**Is the official beta the paper's beta-recall?** No. It is the coverage score described in the earlier reviews, and the official code calls it coverage. At beta = 1 it coincides with Eq. 9 with k = 1 (both 0.528 on the Gaussians, E4), because the ball is then all of S. Below beta = 1 it differs in two ways. It takes the nearest synthetic point overall and then requires that point to lie in the ball, instead of taking the nearest synthetic point inside the ball. Its radius comes from the matched points. With k = 1, a perfect generator reaches only about 0.5 at beta = 1, so Dcb saturates near 0.5 (E4). The paper's reported IR_beta presumably came from this repo, but I cannot verify which code produced the paper's tables.

## Differences that make scores disagree on the same inputs

1. **Embedding vs raw (largest).** TU-old vs the official `_OC` pass on MinMax iris: dA 0.954 vs 0.903/0.930 (seeds 0/1); auth 0.507 vs 0.573/0.560 (E2).
2. **Centre in the raw pass.** TU-old uses `ones` and the official raw pass uses mean(X): dA 0.937 vs 0.8955 on standardised iris, 0.954 vs 0.889 on MinMax iris. dB and auth agree exactly.
3. **Embedding hyperparameters.** With the same core, the official 4 x 32 / 1000-epoch net and TU-old's 2 x 200 / 100-epoch net give different scores. On standardised iris the official config **collapsed**: the median of \|\|phi(x) - c\|\| was 0.015, with dA 0.04-0.09. TU-old's config gave dA 0.88-0.89 there. On MinMax data, the official preprocessing, both behave (E2). The official defaults assume MinMax-scaled inputs.
4. **Seeds.** The official code seeds once at import, so results depend on call order. TU-old does not seed at all. In my runs, beta and authenticity varied by up to 0.23 between seeds (E2).
5. **Steps.** OFF and TU-new fix 30 steps; TU-old uses `steps`.
6. **The `target` column.** The official tabular driver embeds the label along with the features. A caller who passes features only gets different numbers.
7. **Errors.** With n_synth > n_real, OFF and TU-new raise `IndexError`; TU-old returns `None` (E3).
8. **Side effect.** Importing OFF silences all Python warnings process-wide (OFF:23-25, confirmed in E1). TU-new dropped this.

## Bugs (file:line)

| ID | Location | Status |
|---|---|---|
| A1 authenticity indexing and direction | OFF:80; TU-old:480; TU-new:77; SDRI:490; `audit.py:83`, `:97`; synthcity `eval_statistical.py:627` | Upstream, never fixed. Order-dependent (0.453/0.467/0.507 for the same set), wrong for n_synth < n_real (0.707 vs paper 0.400), `IndexError` for n_synth > n_real |
| A2 audit filters the wrong rows | `audit.py:84-85` | Upstream only. The mask has one entry per *real* row, but its True positions are used to select *synthetic* rows |
| A3 coverage, not recall; radius from matched points | OFF:61-64, :72; TU-old:457, :465; TU-new:54, :62 | Upstream by design, named "coverage". Saturates near 0.5 |
| A4 Delta rectangle rule | OFF:83-84 and copies | Upstream. -0.035 at the extremes (12-17 E5) |
| A5 SoftBoundary overwritten, R never updated | `OneClass.py:42-51`, `:190`; TU-old:117-126, :265 | Upstream, copied |
| A6 `.detach.cpu()` | `OneClass.py:206` | Upstream. Fixed in TU-old; present in SDRI |
| A7 validation split never used | `OneClass.py:146-148` | Upstream. Moot with the default `train_prop=1.0` |
| A8 embedding unused | TU-old:512, :533 | **tim_utils drift**. The official pipeline embeds (combined.py:50-57) |
| A9 import-time global effects | OFF:23-25 (warnings); `networks.py:46` (seed) | Upstream. TU-new removed the warnings filter |

## Checks of the earlier comparisons

- 12-17 "TU-new and TU-old share one core; both from upstream, unchecked": **confirmed**. TU-new equals OFF line for line (diff above, E1).
- 12-17 and 12-18 "the authenticity query runs in the wrong direction": **confirmed**. The provenance is ADS-GAN identifiability.
- 12-18 "SDRI's embedding fix matches the paper (c = 1, embedded)": **confirmed against the official code**. It also matches `combined.py`. The official code additionally reports a raw pass with c = mean(X), which neither review mentioned.
- 12-18 "the official net is 3 x 32, d_z = 25, 80/20": that is the *paper* appendix. The official `main_tabular.py` uses 4 hidden layers of 32, rep_dim = d, no split, and 1000 epochs.
- 12-18 "paper-style IRb separates good (0.94-0.96) from collapsed (0.37)": **not reproduced in raw space**. My literal Eq. 9 estimator on 4-d Gaussians gives k = 5: good 0.603, collapsed 0.778. With k = 5 the good curve overshoots the diagonal (R = 0.79 at beta = 0.52), while the collapsed curve sits near it. With k = 1: good 0.633, collapsed 0.398 (E4). The 12-18 numbers were measured on SDRI embeddings, which I did not rerun. Neither estimator is calibrated so that a perfect generator gives 1.

## Experiments

Setup: iris, random 75/75 split. "Standardised" uses Y = other half + N(0, 0.1); "MinMax" uses N(0, 0.03). The official net comes from the copied `OneClass.py` with the `main_tabular.py` defaults. The `combined.py` OC branch was replicated inline (7 lines), because `combined.py` imports modules that were not available (WD, FID, Parzen, PRDC; TensorFlow).

**E1, the cores on identical inputs (standardised iris, raw).** OFF, TU-new and the TU-old core give equal outputs for all six return values. With centre `ones`: dA 0.9370, dB 0.4722, auth 0.4533. With centre mean(X): dA 0.8955; dB and auth unchanged. TU-old `compute_metrics` gives 0.9370 / 0.4722 / 0.4533, which equals the core on raw data with `ones` and reproduces the 12-17 E1 numbers. After importing OFF, `warnings.filters[0]` is `('ignore', ...)`.

**E2, official pipeline vs tim_utils** (dA / dB / auth)

| | standardised, seed 0 | standardised, seed 1 | MinMax, seed 0 | MinMax, seed 1 |
|---|---|---|---|---|
| Official raw pass (c = mean X) | .8955 / .4722 / .4533 | same | .8888 / .5016 / .5067 | same |
| Official `_OC` (official net) | .0437 / .1255 / .7067 | .0860 / .1393 / .8000 | .9034 / .5248 / .5733 | .9299 / .4510 / .5600 |
| median \|\|phi(x) - 1\|\| | 0.015 (collapsed) | 0.020 | 0.240 | 0.257 |
| Same core, TU-old net config | .8909 / .3959 / .7200 | .8840 / .6248 / .4933 | .9087 / .4604 / .5733 | .9083 / .5100 / .4267 |
| TU-old `compute_metrics` | .9370 / .4722 / .4533 | same | .9541 / .5016 / .5067 | same |
| Paper authenticity on official embedding | .920 | .760 | .400 | .307 |

The "TU-old net config, seed 0, standardised" row reproduces 12-17 E3 (0.891 / 0.396 / 0.72).

**E3, authenticity (standardised iris, raw).** Columns: OFF = TU-new = TU-old; paper (synthetic-anchored); OFF without the index; 1 - identifiability (official ADS-GAN code).

| Synthetic set | OFF | paper | unindexed | 1 - ident |
|---|---|---|---|---|
| Y | .4533 | .4800 | .5600 | .5600 |
| Y reversed | .4667 | .4800 | .5600 | .5600 |
| Y shuffled | .5067 | .4800 | .5600 | .5600 |
| Y[:20] | .7067 | .4000 | .7733 | .7733 |
| X + 1e-3 (copies) | 0 | 0 | 0 | 0 |
| Y + 10 | 1 | 1 | 1 | 1 |
| 150 synth vs 75 real | `IndexError: index 118 is out of bounds ... size 75` (TU-old `None`) | .5000 | .5200 | .5200 |

**E4, beta on 4-d Gaussians, n = 500, raw, centre 0.**
- Good generator: OFF dA .963, Dcb .503, coverage at beta = 1 .528.
- Collapsed generator (inner 30%): dA .317, Dcb .444, coverage at beta = 1 .356.
- Literal Eq. 9 IRb, k = 5: .603 good / .778 collapsed. With k = 1: .633 / .398.

**Not run:** `main_tabular.py` end to end (needs TensorFlow, generators, `utils`, COVID data); `combined.py` as imported; `audit.py`. The GAN-based official numbers in the paper were not reproduced.

## Recommendation

1. **Reproducing the official numbers:** in TU-old `compute_metrics`, embed X and Y with the trained net and call one core (TU-new, with an `n_steps` argument) with `real_embedding.c`. That matches the official `_OC` keys structurally, as SDRI already does. If you need the official net settings, use 4 x 32, 1000 epochs, lr and weight decay 2e-3, and MinMax inputs, and document that they collapse on standardised data. Optionally also return the official raw pass (centre mean(X)).
2. **Authenticity:** do not aim for parity with the official value, which is order-dependent and crashes when n_synth > n_real. Implement the paper's synthetic-anchored test. Optionally expose `1 - identifiability` as a separately named real-anchored score. Remove the bare `except`. Document that the result intentionally differs from evaluation.py:80 and synthcity.
3. **Beta:** keep the official name, **beta-coverage**, for `delta_beta`, and say in the docstring that it is not the paper's IR_beta and saturates near 0.5. Do not present TU-old's `beta_recall` as official: it is not in the official metric or pipeline files, and a literal Eq. 9 estimator is itself uncalibrated (E4).
4. **PR #7:** the TODOs are accurate. You could add that the line is upstream at `metrics/evaluation.py:80`, still present at repo head 093910e and in synthcity, and that the intended fix queries the real index with the synthetic rows.
