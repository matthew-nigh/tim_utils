# alpha_beta_prec_recall.py vs new_alpha_beta.py

Branch `todo/authenticity-indexing-bug` (PR #7, commit 73e3695). Files under `tim_utils/syn_data/`.
Experiments were run with the tu-venv (numpy, torch, scikit-learn). Scripts are in `/tmp/ab_cmp/`. No repo files were changed.

## Summary

- `new_alpha_beta.compute_alpha_beta` is one function. It contains the same alpha-precision / beta-coverage / authenticity code as `alpha_beta_prec_recall.compute_alpha_precision`. The only differences are three API details: it takes a centre array instead of a fitted `OneClassLayer`, `n_steps` is fixed at 30, and the authenticity step has no `try/except`.
- On the same embedded inputs and centre, the two return identical curves, Deltas and authenticity (E3).
- `alpha_beta_prec_recall.py` is the full pipeline. It trains a one-class network, computes beta-recall (kNN or OC variant) and calls `compute_alpha_precision`. Its public entry point `compute_metrics` is what `tim_utils.syn_data` and the README advertise.
- **Biggest practical issue: `compute_metrics` never uses the trained embedding for alpha-precision, beta-coverage or authenticity.** It passes raw `X, Y` with the centre `ones(d)`. Its output is bit-identical to `compute_alpha_beta(X, Y, ones(d))` for any torch seed (E1). With an off-centre `ones` point, alpha-precision misses mode collapse: Delta-alpha is 0.31 with the true centre but 0.65 with `ones` (E2b).
- **The authenticity TODO is accurate.** Synthetic indices are used to index a per-real-row array. The result depends on the order of the synthetic rows (0.37 to 0.47 for the same set). It is wrong when n_synth < n_real (0.71 vs 0.40 correct). When n_synth > n_real it raises `IndexError` (new file) or quietly returns `None` (old file). The TODO under-describes the bug in one way: the neighbour query runs in the wrong direction, so this is not only an indexing slip.
- **Recommendation:** keep `alpha_beta_prec_recall.compute_metrics` as the public API. It should embed the data and then call a single shared metric core. `new_alpha_beta.py` should become that core (with an `n_steps` argument) or a thin alias, not a second copy.

## Purpose and public API

| | `alpha_beta_prec_recall.py` (563 lines) | `new_alpha_beta.py` (83 lines) |
|---|---|---|
| Added | 2025-05-06 (bd5c6a2) | 2025-05-07 (ff4f529), Alaa & van Breugel BSD header |
| Role | Full pipeline: one-class NN embedding, beta-recall, alpha-precision, beta-coverage, authenticity | Bare metric function; the caller supplies the data (ideally already embedded) and the centre |
| Main entry | `compute_metrics(X, Y, embed_synthetic=False, steps=30, verbosity=False)` returns a dict: `alphas, beta_recall, alphas_a, alpha_precision, beta_coverage, delta_alpha, delta_beta, authenticity` | `compute_alpha_beta(real_data, synthetic_data, emb_center)` returns a tuple `(alphas, alpha_precision_curve, beta_coverage_curve, Delta_precision_alpha, Delta_coverage_beta, authenticity)` |
| Other public names | `OneClassLayer(params, hyperparams)` with `.fit(x, verbosity)`; `compute_alpha_precision(real, synth, real_embedding, n_steps)` returns the same 6-tuple as the new file; `compute_beta_recall_kNN(...)` and `compute_beta_recall_OC(...)` return `(alphas, beta_recall_curve)`; `embed_data_numpy`, `build_network`, `feedforward_network`, losses, module-level `params`/`hyperparams` dicts | none |
| Exported by `syn_data/__init__.py` | `compute_metrics`, `OneClassLayer`, module | `compute_alpha_beta`, module |

A caller who follows the README (`syn_data/__init__.py:9-15`, README line 11) uses `compute_metrics`, i.e. `alpha_beta_prec_recall.py`. `compute_alpha_beta` is exported but not documented.

**Relationship.** `new_alpha_beta.py` is not a revision of the other file. It is a stand-alone copy of the authors' metric function, committed a day later. Line for line, `compute_alpha_precision` (`alpha_beta_prec_recall.py:425-488`) equals `compute_alpha_beta` (`new_alpha_beta.py:20-83`), except for:
1. the centre comes from `real_embedding.c` (`:427`) instead of the `emb_center` argument (`new:23`);
2. `n_steps` is a parameter instead of the hard-coded 30 (`new:25`);
3. `try/except: authenticity = None` (`:479-483`) wraps the authenticity line (`new:77`).

The Dec 8 docstring at `alpha_beta_prec_recall.py:3-4` says the code "closely follows" `new_alpha_beta.py`. That is accurate for the code, but chronologically the old file came first. Both derive from the upstream authors' code. I did not check against upstream, which was not available offline.

## How each metric is computed

The metric core is shared by both files. `R` is the real data and `S` the synthetic data, in whatever space the caller passes.

- **alphas**: `linspace(0, 1, n_steps)`.
- **alpha-precision**: `Radii[k]` is the alpha_k-quantile of ||R - c||, where c is the supplied centre. `P(alpha_k)` is the fraction of S with ||S - c|| <= `Radii[k]`. This matches the paper's definition if c is the centre of the real data's one-class sphere and the data are embedded.
- **beta-coverage**: for each real row, `real_to_synth` is the distance to its nearest synthetic row j(i), and `real_to_real` is its leave-one-out nearest-real distance (column 1 of a k=2 query). Let `d_i` = ||S[j(i)] - mean(S)||. The radius is the alpha_k-quantile of `d_i`, so it uses only the n_real matched synthetic points (duplicates included), not all of S. Coverage is mean over i of `[real_to_synth <= real_to_real] * [d_i <= radius_k]`.
- **Delta scores**: `1 - 2 * sum|alphas - curve| * (1/(n_steps-1))`. This is a left-plus-right rectangle sum over n points.
- **authenticity**: `mean(real_to_real[real_to_synth_args] < real_to_synth)`. This is the bug discussed below.

Extra steps only in `alpha_beta_prec_recall.py`:

- **Embedding**: `OneClassLayer` is a 2-layer bias-free ReLU MLP with `rep_dim = input_dim`. It uses a fixed centre `c = ones(d)` (`:512`) and AdamW for 100 full-batch epochs. The default `LossFn="SoftBoundary"` is overwritten inside the loss to `mean(dist)/nu` (`:117-126`), so R is ignored. The R update is commented out (`:265`).
- **beta-recall, kNN path** (default `embed_synthetic=False`, `compute_beta_recall_kNN`, `:337-382`): this path does embed both sets with the real network. For each alpha it tunes k in 2..9 on two halves of the real data (`tune_nearest_neighbors`, `:295-307`). It then computes the same coverage-style quantity, but with the k-th neighbour instead of the 1st (`real_to_real[:, -1]`, `:324`) and a synthetic radius taken over **all** synthetic points (`:332`).
- **beta-recall, OC path** (`embed_synthetic=True`, `:384-423`): trains a second network on Y. Recall is the fraction of real points, embedded by the synthetic network, that fall inside the synthetic alpha-quantile ball.
- `compute_alpha_precision` is called on **raw** `X, Y` (`:533`) with the real network's centre `ones(d)`. So alpha-precision, beta-coverage and authenticity come out in input space around an arbitrary point. beta-recall comes out in embedded space.

## Differences that make them disagree on the same inputs

| Difference | Effect |
|---|---|
| `compute_metrics(X, Y)` works on raw data around `ones(d)`; `compute_alpha_beta(eX, eY, c)` is meant for embedded data | On iris, embedded-space Delta-alpha is 0.891 vs 0.937 from `compute_metrics` (E3) |
| Centre choice: `ones(d)` vs whatever the caller passes | Delta-alpha for a mode-collapsed generator is 0.306 with the true centre, 0.650 with `ones`, 0.792 with `3*ones` (E2b) |
| `n_steps` fixed at 30 in the new file vs `steps` in the old | Delta-alpha is 0.894 at 10 steps vs 0.891 at 30 (E3) |
| Authenticity when n_synth > n_real | New file raises `IndexError`; old file returns `None` (E4) |
| Centre type | The old file calls `torch.tensor(tensor)`, which emits a warning. The new file accepts numpy; a float64 centre silently promotes the distances to float64 |
| Return type | dict (old `compute_metrics`) vs 6-tuple (new; also old `compute_alpha_precision`) |
| beta-recall vs beta-coverage (both in the old dict) | These are different quantities: embedded vs raw space, k-th vs 1st neighbour, radius over all vs matched synthetic points. On iris at alpha=1, recall is 0.80/0.64 (seed 0/1) vs coverage 0.44 (E1) |

With identical embedded inputs, the same centre and 30 steps, all outputs match exactly (E3).

## Bugs and correctness issues

Locations refer to the PR #7 head. The Dec 8 review's line numbers are now shifted by about 7 lines.

**B1. Authenticity indexing (both files):** `alpha_beta_prec_recall.py:480`, `new_alpha_beta.py:77`.
`real_to_synth_args[i]` is the index of the synthetic row nearest to real row i. It is used to index `real_to_real`, which has one leave-one-out distance per real row, and the result is compared with `real_to_synth[i]`.
- When n_synth > n_real, `IndexError` is raised if some argument is >= n_real. E4 reproduces it: "index 75 is out of bounds for dimension 0 with size 75". The old file's bare `except` returns `None` (`:482-483`), and would also hide any other error. `tests/test_torch.py:52` (`0.0 <= res["authenticity"]`) would then fail with `TypeError`, but the test uses equal sizes, so it never hits this case.
- When n_synth <= n_real, there is no error but the answer is wrong. It depends on the order of the synthetic rows: 0.453 / 0.467 / 0.373 for the same set original / reversed / shuffled, while the paper value is 0.48. With 20 synthetic vs 75 real, it gives 0.707 vs 0.40 correct.
- It happens to give the right answer at the extremes: near-copies give 0.0 and a far-away Y gives 1.0. This is because `real_to_synth` dominates the comparison there.

**Is the TODO accurate?** Yes, in both files, sentence by sentence. The argument and array semantics are right. "can raise IndexError" when n_synth > n_real is right (it is not guaranteed). The old file's note about the bare `except` returning `None` is right. "Mismatched rows even when sizes line up" is right.
- What it leaves out: the paper defines authenticity per synthetic sample. For synthetic row j, find its nearest real row i*; j is authentic if d(j, i*) > d(i*, nearest other real). That needs a query of the real-data NN index with the synthetic rows. The code queries the synthetic index with the real rows and averages over real rows. So the variable naming suggests the fix is to swap the query direction, not just drop the indexing. Dropping the indexing (`real_to_real < real_to_synth`) gives a different, real-anchored quantity (0.56 vs 0.48 on iris).
- "Inherited from the original authors' code" fits the copyright header in `new_alpha_beta.py`. I could not check it against upstream.

**B2. The embedding is unused for three of the four metrics (old file):** `:533` (raw `X, Y`), `:512` (centre `ones`), `:427`.
Confirmed (E1): with torch seeds 0 and 1, the alpha-precision curve, the coverage curve, both Deltas and authenticity are bit-identical to each other and to `compute_alpha_beta(X, Y, ones(4))`. Only beta-recall changes. The results are not translation-invariant: Delta-alpha goes from 0.937 to 0.934 after shifting the data by +5. They are centre-sensitive enough to hide mode collapse (E2b).

**B3. The beta-coverage radius uses matched synthetic points:** `alpha_beta_prec_recall.py:457`, `new_alpha_beta.py:54`.
The quantile is over the nearest-synthetic-point distances of the n_real matched points, which include duplicates. On embedded iris, only 41 of 75 synthetic rows were matched, and the median radius was 0.314 vs 0.347 over all of S (E6). The kNN recall path uses all of S (`:332`), so the two paths are inconsistent. A synthetic generator that drops part of the support therefore also shrinks the coverage radius.

**B4. Delta rectangle-rule bias (both files):** `:485-486`, `new:80-81`.
It sums n points times 1/(n-1). A curve stuck at 0 or 1 scores -0.0345 instead of 0 at 30 steps (E5). This is minor; a trapezoid rule would fix it.

**B5. `SoftBoundaryLoss` overwrites itself** (`:117-126`, with the R update commented out at `:265`). The effective loss is `mean(||f(x) - 1||^2)/nu`, so `Radius` and `nu` only rescale it. A bias-free network can also map everything to near `c`, the usual Deep-SVDD collapse risk. Confirmed by reading the code.

**B6. Non-reproducible results and global state.** There is no seed argument; `torch.manual_seed(1)` was removed in 849aa38. Between seeds, beta-recall differs by up to 0.20 on iris (E1). `compute_metrics` mutates the module-level `params`/`hyperparams` (`:510-512`, `:519`).

**B7. `embed_synthetic="skip"` still trains the synthetic network.** `"skip"` is truthy, so `:517-521` runs before the `== "skip"` check at `:525`. The work is wasted and the result is unaffected. Confirmed by reading the code.

**B8. Problems in the kNN recall path** (`:295-382`):
- the `radius` argument of `evaluate_beta_recall_kNN` is unused (`:309`, recomputed at `:332`);
- the split drops row `n//2` (`:369-370`);
- tuning treats the second real half as "synthetic" (`:373`);
- alpha-precision is computed in embedded space and then thrown away (`:362-363`, and the append is commented out at `:378`);
- `synth_center` from `synthetic_embedding` is overwritten (`:348`, `:352`);
- k is re-tuned for every alpha, about 8 x n_steps kNN fits; one `compute_metrics` call took 7 to 11 s on 75 rows.

**B9. CUDA device mismatch** (`:191-197` vs `:561-563`). The model moves to cuda if available, but `embed_data_numpy` feeds it CPU tensors and calls `.numpy()`. Found by reading the code; not tested, since there was no GPU.

**B10. Numpy-only input (both files).** `synthetic_data[real_to_synth_args]` on a DataFrame raises `KeyError: 4` (E7). `OneClassLayer.fit` also needs numpy (`torch.from_numpy`).

**B11. Minor.**
- `nn_size` is unused (`:429`, `new:26`).
- `.squeeze()` turns arrays into scalars when n=1 (`:450-452`, `new:47-49`).
- The tests check only shapes and ranges (`tests/test_torch.py:39-62`).

## Dec 8 review claims, checked

| Claim (review item) | Verdict |
|---|---|
| 5: authenticity indexing; `IndexError` swallowed to `None` | Correct (E4). Line numbers are now `:480` and `new:77`. "Inherited from `new_alpha_beta.py`" has the file history backwards (the old file was committed first); both come from upstream. The review misses the silent-wrong case when n_synth <= n_real |
| 6: embedding unused for alpha / coverage / authenticity | Correct, and stronger than stated: outputs are bit-identical across seeds and to `compute_alpha_beta(X, Y, ones)` (E1) |
| 7: `SoftBoundaryLoss` overwrite, R ignored | Correct (code reading) |
| 8: CUDA mismatch | Plausible from code reading; no GPU to test |
| 9: seed removed; global dict mutation | Correct (git diff 849aa38; E1 shows recall varies by 0.20 between seeds) |

## Experiments

Setup: iris, standardised, split 75/75 at random. "Real" X is one half; "synthetic" Y is the other half plus N(0, 0.1) noise. 30 steps and 100 epochs unless noted. E2b uses 4-d Gaussians with n=500.

| ID | What | Result |
|---|---|---|
| E1 | `compute_metrics` (seeds 0 and 1) vs `compute_alpha_beta(X, Y, ones)` | Delta-alpha 0.937, Delta-beta 0.472, auth 0.453 for all three; curves bit-identical. beta-recall[::6] is [.013 .253 .387 .587 .80] for seed 0 vs [0 .2 .36 .533 .64] for seed 1 |
| E2 | Shift data by +5 | Centre `ones`: Delta-alpha 0.937 to 0.934. Centre at the real mean: 0.8955 to 0.8955 (invariant) |
| E2b | Mode-collapsed Y (inner 30% of N(0, I)) vs a good generator | Delta-alpha collapsed: 0.306 (centre 0), 0.650 (`ones`), 0.792 (`3*ones`). P at alpha of about 0.31: 1.00 / 0.48 / 0.29. Good generator: 0.974 to 0.975 for any centre |
| E3 | Same embedded eX, eY and centre into both functions | Identical curves; Delta-alpha 0.891 for both, Delta-beta 0.396 for both, auth 0.72 for both. With `n_steps=10`, Delta-alpha is 0.894 |
| E4 | Authenticity: buggy / paper (synthetic-anchored) / real-anchored | Y: .453/.48/.56. Reversed rows: .467/.48/.56. Shuffled rows: .373/.48/.56. Y+10: 1/1/1. Near-copies: 0/0/0. 150 synthetic vs 75 real: `IndexError` (new) / `None` (old) / paper value .267. 20 synthetic: .707 vs .40 |
| E5 | Delta bias | Perfect curve gives 1.0; a curve fixed at 0 or 1 gives -0.0345 |
| E6 | Coverage radius quantiles (.25/.5/.75), embedded | Matched: .154/.314/.519. All of S: .208/.347/.638. 41 of 75 rows matched |
| E7 | pandas input | `KeyError: 4` |

## Recommendation

- Keep **`alpha_beta_prec_recall.compute_metrics`** as the public API. It is the documented entry point and the only one that offers beta-recall and the embedding. It should embed X and Y with the real network and pass the embedded data and `real_embedding.c` to the metric core.
- Keep **one** metric core. `compute_alpha_beta` and `compute_alpha_precision` are duplicates. Make `new_alpha_beta.compute_alpha_beta` the core, give it an `n_steps` argument, and have `compute_alpha_precision` delegate to it, or delete one of them and keep an alias for the exported name.
- In separate PRs, not PR #7:
  - fix authenticity by querying the real-data NN with the synthetic rows (B1) and remove the bare `except`;
  - take the coverage radius over all synthetic points (B3);
  - add a `seed` argument and stop mutating the module globals (B6);
  - fix the `"skip"` branch (B7) and the device handling (B9);
  - add value tests: an identical-distribution generator should give Delta near 1, a mode-collapsed one should give a low Delta-alpha, and authenticity should be invariant to permuting the synthetic rows.
- PR #7 itself (TODO comments only) is accurate and safe to merge. Consider adding to the TODO that the intended computation queries the real-data NN with the synthetic points.
