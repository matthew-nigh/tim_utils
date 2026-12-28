# tim_utils vs SynDataRealImpact: alpha-precision / beta-recall / authenticity

Date: 2026-12-18. tim_utils at PR #7 head (`todo/authenticity-indexing-bug`, 4e1d8ef). SynDataRealImpact (SDRI) copies are in `/workspace/tim-utils-pr7/SynDataRealImpact/` (default branch). No repo files were changed. Scratch scripts are in `/tmp/sdri_cmp/` (`exp.py`, `exp2.py`) and were run with the tu-venv (torch 2.15 CPU, sklearn 1.9.1).
Paper source: the local copy `/workspace/synthetic-data-papers/pdfs/alpha-precision-alaa-2022.clean.txt` (Sec. 3-4 and Appendix on one-class embeddings). Nothing was fetched.

Abbreviations: **TU-old** = `tim_utils/syn_data/alpha_beta_prec_recall.py`, **TU-new** = `tim_utils/syn_data/new_alpha_beta.py`, **SDRI** = `SynDataRealImpact/alpha_beta_prec_recall.py`.

## Summary

- **Only one SDRI file implements the metrics: `alpha_beta_prec_recall.py`.** It is a fork of TU-old with a few edits. `calculate_alpha_beta.py` is a distributed batch driver that saves only `delta_alpha` and `delta_beta`. `vds_metrics.py` is a jupytext notebook. A few of its cells call SDRI `compute_metrics`, but its main results table comes from a different module, `vds_implementation`, which is not among the copies. `synData_fx` and `initial_vds` are also missing.
- **SDRI does use the trained one-class embedding** for alpha-precision, beta-coverage and authenticity. It adds three lines under a `###TESTING` comment (`SDRI:442-444`) that embed X and Y with the real network before the metric core. The centre is still `ones(d)`, which is what the paper uses for tabular data. Empirically, SDRI output equals `new_alpha_beta.compute_alpha_beta(phi(X), phi(Y), ones)` exactly (S1). So SDRI fixes the earlier review's B2. TU-old still has B2: its output is the same for every seed.
- **The authenticity indexing bug is still present in SDRI**, unchanged (`SDRI:490`, with a bare `except` at `:492`). It now runs in embedded space. It depends on row order (0.48 vs 0.427 for the same synthetic set reversed). It is wrong when n_synth < n_real (0.68 vs 0.30). It returns `None` when n_synth > n_real (S3). The pipeline never saves authenticity, so no SDRI result file is affected.
- **Biggest score difference, apart from the embedding:** none of the three implementations computes the paper's beta-recall in `delta_beta`. They compute "beta-coverage", which uses a 1-NN radius. Even a perfect generator scores only about 0.43-0.52 (S4), while a paper-style estimator with k=5 gives 0.94-0.96. `calculate_alpha_beta.py` saves exactly this coverage-based number as "beta".
- **SDRI-only changes:** `train_prop=0.8` (no shuffle, and the validation loss is never used), `epochs=20`, a module-level `torch.manual_seed(1)`, and no `"skip"` branch, so `embed_synthetic='skip'` trains a second network and runs OC beta-recall. There is also a crash in the `OneClass` validation path (`.detach.cpu()`, `SDRI:294`).
- **Closest to Alaa et al. 2022:** SDRI for alpha-precision and the embedding setup (embedded space, c = 1, 80/20 split). On authenticity none of the three matches the paper. On beta-recall none matches either; the closest is the kNN path in TU-old and SDRI (`beta_recall` key), which tunes k but still differs from the paper.
- **Recommendation:** port SDRI's embedding fix into tim_utils (embed in `compute_metrics`, then call a single core). Fix authenticity there, and correct the beta estimator or relabel it. Then have SDRI import tim_utils instead of keeping a fork.

## Which SDRI files do what

| File | Role | Metric code? |
|---|---|---|
| `alpha_beta_prec_recall.py` (574 lines) | Fork of TU-old: `OneClassLayer`, `compute_beta_recall_kNN/OC`, `compute_alpha_precision`, `compute_metrics` | Yes, the only implementation |
| `calculate_alpha_beta.py` (75 lines) | `torchrun`-style loop over 25 seeds x 5 train sizes x 10 "gen" levels. Reads parquet real/synthetic data and calls `compute_metrics(real, syn, embed_synthetic='skip', steps=30)` (`:52`). Saves `delta_alpha` and `delta_beta` as `.npy` (`:56-57`). A Simpson-rule IP is commented out (`:53-54`) | No |
| `vds_metrics.py` (771 lines) | Notebook. Imports `alpha_beta_prec_recall.compute_metrics` (`:23`, used at `:102`, `:106`, `:127`, `:747`). Most later cells use `vds_implementation.compute_metrics(..., cross_fit=2)` (`:132-137`, `:148`, ...) and read `integrated_alpha_precision`/`integrated_beta_recall`. The LaTeX table at `:356-372` (baseline I_beta about 95) comes from those `vds_implementation` results | No (driver only) |

Not runnable here: `calculate_alpha_beta.py` needs `RANK`/`LOCAL_RANK`/... environment variables, `from tim_utils import *` (for `T`, `pd`, `os`, `sys`), and `syn_data/data/...parquet` files. `vds_metrics.py` needs `../data/*.npy|parquet|csv`, `synData_fx`, `initial_vds`, `vds_implementation`, `tim_utils.kde`, and contains raw LaTeX at `:356` (so it is not valid as a `.py` script). I imported only the SDRI metric module and ran it on iris and Gaussians. **The table in `vds_metrics.py` cannot be checked against `alpha_beta_prec_recall.py`, because it was produced by a module I do not have.**

The diff from SDRI to TU-old is small. TU-old dropped the `###TESTING` embedding lines (`SDRI:442-444`), the module seed (`SDRI:26`) and `**kwargs`/`n_steps` (`SDRI:524`). It restored epochs 100 and train_prop 1. It added a `"skip"` branch, fixed `.detach()`, uncommented the unused real-embedding lines in the OC path, and added the TODO.

## Side-by-side

| Aspect | TU-old `compute_metrics` | TU-new `compute_alpha_beta` | SDRI `compute_metrics` | Paper (Alaa et al. 2022) |
|---|---|---|---|---|
| Space for alpha-P / coverage / authenticity | **raw** X, Y (`:533`) | whatever the caller passes | **embedded** phi(X), phi(Y) (`:442-444`) | embedded (Sec. 4) |
| Centre for alpha-P | `ones(d)` in raw space (arbitrary) | caller's `emb_center` | `ones(d)` in embedded space (= training target) | c_r = 1 for tabular (App.) |
| alpha-P | fraction of Y with \|\|y-c\|\| <= alpha-quantile of \|\|x-c\|\| | same | same, on embeddings | same |
| `delta_beta` quantity | "coverage": real i covered if d(i, NN_synth) <= d(i, 1-NN real) and that NN synth is inside the alpha-ball around mean(S); radius from *matched* synth points | same | same, on embeddings | beta-recall: nearest synth *among those inside* B(c_g, r_beta), r_beta over *all* synth, radius NND_k with k about 5 |
| `beta_recall` key | kNN path (k tuned 2..9, all-synth radius), embedded; `None` for `'skip'` | n/a | kNN path if `False`; OC path for `True` **or `'skip'`** | kNN (main) or OC (appendix) |
| Authenticity | `real_to_real[real_to_synth_args] < real_to_synth` (`:480`), bare `except` gives `None` | same (`:77`), no `except` | same (`:490`), bare `except` (`:492`), embedded space | per synthetic j: nearest real i*; authentic if d(j, i*) > d(i*, D_real minus i*) |
| IP / Delta | `1 - 2*sum\|.\|*(1/(n-1))` (rectangle) | same | same | `1 - 2*integral` |
| Embedding net | 2 layers x 200, rep_dim = d, 100 epochs, all data | n/a | 2 x 200, rep_dim = d, **20 epochs, first 80% of rows** | 3 x 32, d_z = 25 (tabular); 80/20; tuned on val loss |
| Loss | SoftBoundary, overwritten to `mean(dist)/nu`, R never updated | n/a | same | SoftBoundary with r optimised |
| Seeding | none | n/a | `torch.manual_seed(1)` at import (`:26`) | n/a |

## Differences that make scores disagree on the same inputs

1. **Embedding (largest).** On iris, seed 0: TU-old dA 0.937 vs SDRI 0.870. TU-old ignores the seed; SDRI moves with it (dA 0.870/0.905/0.887 for seeds 0-2). On collapsed Gaussians TU-old gives 0.672, while SDRI gives 0.431/0.366, much nearer the true-centre value of 0.319 (S4). SDRI detects mode collapse; TU-old mostly does not.
2. **Training differences.** SDRI trains for 20 epochs on the first 80% of rows. TU-old trains for 100 epochs on all rows (its embedding only feeds `beta_recall`). Because the split is not shuffled, row order matters: sorting the same X by column 0 moves SDRI dA from 0.87-0.905 to 0.92-0.93 over three seeds (exp2).
3. **`embed_synthetic='skip'`.** In SDRI, `beta_recall` is the OC curve (`[0 .16 .32 .707 .8]`); in TU-old it is `None`. `delta_*` are unaffected. SDRI also trains an extra network, which advances the torch RNG for later calls.
4. **Seeding.** Because SDRI seeds once at import, back-to-back calls on the same input differ (0.905 then 0.896, exp2). In `calculate_alpha_beta.py` a given result depends on the rank layout and on which loop iteration it was.
5. **Authenticity.** The bug is the same, but SDRI computes it in a different space, so the values differ from TU-old (0.48 vs 0.453 on iris, seed 0).

With identical embedded inputs and centre, SDRI equals TU-new exactly (S1, "curves equal=True").

## Bugs (file:line)

| ID | Where | Status in SDRI | Note |
|---|---|---|---|
| B1 authenticity indexing | TU-old `:480`, TU-new `:77`, **SDRI `:490`** | **Present, unchanged** | Synthetic indices go into a per-real array; the query direction is also wrong. SDRI swallows `IndexError` to `None` (`:492`). Not saved by `calculate_alpha_beta.py`, so results are unaffected |
| B2 embedding unused | TU-old `:533` | **Fixed** (`SDRI:442-444`) | SDRI = TU-new on (phi(X), phi(Y), ones), verified |
| B3 coverage radius over matched synth points | TU-old `:457`, TU-new `:54`, SDRI `:474` | Present | Also differs from the paper (radius over all synth points) |
| B12 coverage is not beta-recall | TU-old `:465`, TU-new `:62`, SDRI `:482` | Present | k = 1 (NN of real), and only the single nearest synth point is tested for ball membership. Perfect generator gives dB of about 0.45 (S4) |
| B4 rectangle-rule Delta | all three | Present | Minor (-0.035 offset at the extremes) |
| B5 SoftBoundary overwritten, R fixed | TU-old `:117-126`, `:265` | Present | |
| S-a `'skip'` not handled | SDRI `:529-540` | SDRI-only | Trains the synthetic network and runs OC recall (TU-old has the branch but still trains, B7) |
| S-b `.detach.cpu()` | SDRI `:294` | SDRI-only | `AttributeError` if `LossFn="OneClass"` with `train_prop != 1` (reproduced) |
| S-c validation unused, no shuffle | SDRI `:234-235`, `:280-296` | SDRI-only | 80/20 split as in the paper, but val loss never selects a model; split by row order |
| S-d 20 epochs | SDRI `:509` | SDRI-only | Paper says tuned; 20 is short but the embedding did not collapse on iris (median \|\|phi(x)-c\|\| 0.31 vs raw 2.34) |
| S-e import-time seed | SDRI `:26` | SDRI-only | Order-dependent results (exp2) |
| S-f Delta vs IP naming | `vds_metrics.py:80-81` | driver | Stores `simpson(\|alpha - P\|)` (= Delta, not IP) as `alpha_score`; later cells use `1-2*simpson` (`:579`) |

B6-B11 from the earlier review (global params mutation, kNN-path issues, CUDA mismatch, numpy-only input, minor issues) also apply to SDRI unchanged, since the code is the same. The B8 split comment is literally marked `"this needs to be fixed"` at `SDRI:383`.

### Checks of the earlier (2026-12-17) comparison

- B1 / TODO wording: still accurate, and it applies verbatim to SDRI. Its addition (query the real index with the synthetic rows) matches the paper text (Sec. 4, "Authenticity classifier").
- B2: correct for tim_utils; reproduced here (TU-old dA 0.937 for seeds 0 and 1). It is **not** true of SDRI.
- It calls `ones(d)` an "arbitrary point". That is right in raw space, but the paper itself uses c = 1 as the embedding target. So `ones` is correct once the data are embedded, as SDRI does.
- It treats beta-coverage as a legitimate quantity. It did not note that it is not the paper's beta-recall, or that it saturates around 0.5 for a perfect generator (B12, new here).

## Experiments

Setup: iris, standardised, random 75/75 split. Y = other half + N(0, 0.1). 30 steps. Paper-ref = my reference implementation on the same SDRI embedding: alpha-P as in the code; beta-recall per Eq. 9 (nearest synth inside the ball, r_beta over all synth, k = 5); authenticity per Sec. 4; trapezoid IP. "Paper(raw)" = the same authenticity definition on unembedded data.

**S1 (same X, Y, seeds 0 / 1)**

| | dA | dB | auth |
|---|---|---|---|
| TU-old seed 0 / 1 | 0.937 / 0.937 | 0.472 / 0.472 | 0.453 / 0.453 |
| SDRI seed 0 / 1 | 0.870 / 0.905 | 0.494 / 0.394 | 0.480 / 0.587 |
| TU-new on SDRI embedding, c = 1 | 0.870 / 0.905 | 0.494 / 0.394 | 0.480 / 0.587 (identical curves) |
| Paper-ref on SDRI embedding | IPa 0.871 / 0.906 | IRb 0.835 / 0.854 | 0.413 / 0.480 |

**S2** `embed_synthetic='skip'`: SDRI returns OC `beta_recall` `[0 .16 .32 .707 .8]` (every 6th point); TU-old returns `None`. The deltas are identical to S1 seed 0.

**S3 Authenticity (SDRI, seed 0, real network fixed)**

| Synthetic set | SDRI | paper (embedded) | paper (raw) |
|---|---|---|---|
| Y | 0.480 | 0.413 | 0.480 |
| Y reversed | 0.427 | 0.413 | 0.480 |
| Y shuffled | 0.427 | 0.413 | 0.480 |
| Y[:20] | 0.680 | 0.300 | 0.400 |
| X + 1e-3 (copies) | 0.0 | 0.0 | 0.0 |
| Y + 10 | 1.0 | 1.0 | 1.0 |
| 150 synth vs 75 real | **None** | 0.400 | 0.513 |

The SDRI and paper(raw) values coincide at 0.480 for Y only by chance; the reversed row shows the order dependence.

**S4 4-d Gaussians, n = 500, `'skip'`.** Collapsed = inner 30% of N(0, I).

| | TU-old dA / dB | SDRI dA / dB (seed 0, 1) | Paper-ref IPa / IRb (seed 0, 1) | raw, true centre dA |
|---|---|---|---|---|
| good | 0.978 / 0.518 | 0.964 / 0.476, 0.948 / 0.429 | 0.964 / 0.942, 0.948 / 0.960 | 0.955 |
| collapsed | 0.672 / 0.442 | 0.431 / 0.392, 0.366 / 0.414 | 0.431 / 0.373, 0.366 / 0.373 | 0.319 |

The coverage-based dB barely separates good from collapsed (0.43-0.52 vs 0.39-0.44). The paper-style IRb does (0.94-0.96 vs 0.37).

**exp2.** Row order: X random vs sorted by column 0 gives SDRI dA 0.870/0.905/0.887 vs 0.930/0.925/0.920 (seeds 0-2). Consecutive calls without reseeding give 0.905 then 0.896. Running with `LossFn="OneClass"` raises `AttributeError: 'builtin_function_or_method' object has no attribute 'cpu'`.

Timing: the kNN `beta_recall` path takes about 7 s on 75 rows (k re-tuned per alpha); `'skip'` takes 0.1 s. That likely explains why `calculate_alpha_beta.py` uses `'skip'`.

## Which is closer to the paper

- **Alpha-precision:** SDRI. It uses the embedded space with c = 1 and the alpha-quantile ball, exactly as in Sec. 4. TU-new matches only if the caller embeds the data. TU-old is computed in raw space and does not match.
- **Embedding:** SDRI is slightly closer (80/20 split). Both deviate on architecture, loss (R ignored) and the lack of validation-based tuning.
- **Beta-recall:** none of the three in `delta_beta`. The `beta_recall` kNN path (TU-old, and SDRI with `False`) is closest but still tests only the single nearest synth point and tunes k per alpha on a mis-specified split. SDRI's driver saves the coverage number, so its "beta" is not the paper's IR_beta. The `vds_metrics.py` table (baseline I_beta about 95) must come from the unavailable `vds_implementation`; its scale matches paper-style IRb, not this coverage.
- **Authenticity:** none of the three. All carry the same indexing and direction bug.

## Recommendation

1. In tim_utils, adopt SDRI's fix: `compute_metrics` should embed X and Y with the real network and call one shared core (TU-new with an `n_steps` argument) using `real_embedding.c`. Do **not** copy SDRI's `###TESTING` placement, the import-time seed, or `train_prop=0.8` without a shuffle. Instead add a `seed` argument and shuffle before splitting.
2. Fix authenticity once in the core: query the real NN index with the synthetic rows. Remove the bare `except`. Add a permutation-invariance test.
3. Either implement paper beta-recall (nearest synth inside B(c_g, r_beta), r_beta over all synth, k about 5) or rename `delta_beta` to say coverage. Document that it saturates around 0.5.
4. For SDRI: any saved `delta_beta` from `calculate_alpha_beta.py` is coverage-based and seed/order-sensitive. Treat it as a relative comparison only. Check `vds_implementation` (not reviewed here) before citing the table. Longer term, have SDRI import the fixed tim_utils rather than keep a fork.
5. PR #7 (TODO comments) remains accurate. It could note that SDRI carries the same bug at `alpha_beta_prec_recall.py:490`.
