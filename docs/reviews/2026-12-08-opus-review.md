# tim_utils review: focus on `tim_utils/kde.py` (branch `modernize-packaging`, PR #1, compared with `main`)

Environment: scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1. Line refs are given as `kde.py:N` for the PR branch and `main:N` for `git show main:tim_utils/kde.py`. Inside `fit`, PR line = main line + 20. In `nigh_bandwidth`/`sample` the offset is +18.

## Executive summary

- **The density math and the samplers are correct.** `score_samples` is inherited unchanged from sklearn. For gaussian, tophat, epanechnikov, exponential and linear it integrates to 1.000 in 1-D and 2-D, and it matches a brute-force numpy KDE to ≤4e-7 in d=1,2,5. That small residual comes from float32 storage. The custom samplers draw from the same density that `score_samples` evaluates: radial KS tests at n=300k give p=0.58–0.93, and this includes the Epanechnikov `sqrt(Beta(d/2,2))` radius.
- **Critical: `nigh_bandwidth()` can hang forever and can produce negative bandwidths.** It also ignores `start_bandwidth`, returns a bandwidth it never evaluated (up to ~45% wider than the best one it tested), uses an absolute step of 1 so it depends on the data's scale, and silently throws away `sample_weight`.
- **High: fitted data is stored as float32 (`DTYPE`), whereas sklearn uses float64.** For data with large offsets it quantizes the data used for both scoring and sampling. Example: Unix timestamps shift by up to 64 s, and only 61 of 200 values near 1e6 stay distinct.
- **High: array (per-dimension) bandwidths are accepted and used by `sample()`, but `score_samples()` raises `TypeError`.** So you can draw samples from a model whose density you cannot evaluate.
- **High: `"scott"`/`"silverman"` do not scale with the data (same as sklearn).** They give h=0.316 whether the std is 1 or 1000. They are also Gaussian-kernel rules: applied to Epanechnikov in sklearn's parameterization, the kernel std is only h/√(d+4), which is heavy undersmoothing.
- **High/Medium: `fit` overloads `y`.** It is used as reference points for "nigh" and as an "omit_refit" flag. As a result, normal sklearn usage (Pipeline/GridSearch passing `y`, a pandas Series `y`, a list) crashes or silently produces a garbage bandwidth.
- **Medium:** the "nigh" bandwidth costs O(n²) in Python loops when a KDTree k=2 query gives the identical value about 100× faster. It ignores `metric`. When it drives the Epanechnikov sampler, samples sit about as close to training points as real points sit to each other, which is a memorization/authenticity risk for synthetic data. There is no support or boundary handling: 7.7% of samples fall outside [0,1] data, and constant columns become non-constant.
- **Inherited from sklearn:** Gaussian log-densities far in the tails are wrong by tens to hundreds of nats for d≥5 (tree pruning). Cosine normalization is wrong for d≥2 (integrates to 0.36). Epanechnikov was checked and is accurate up to d=50.
- **PR #1 changes to kde.py are sound.** It removes the `bandwidth_` mutation in `sample()`; on main, calling `sample()` then `score_samples()` raises `TypeError` under numpy 2 (verified). It adds sklearn 1.6+ compat shims and explicit imports. It changes no density or sampling math and fixes none of the issues below. The tests (38 pass) only check finiteness, shape and reproducibility, not correctness.

---

## KDE concerns, ranked

### C1. Critical: `nigh_bandwidth()` search can loop forever, go negative, and returns an untested bandwidth
`kde.py:171-200` (main:153-182)

Problems:
- **Infinite loop.** If the starting bandwidth already meets the hold-out threshold, the step becomes −0.5. While the threshold keeps being met the step halves each time (`kde.py:189-190`), so the bandwidth converges to `b0 − 1`. If `b0 − 1` still meets the threshold, the "not OK" branch is never reached and `tune` never becomes False. The step eventually underflows to 0.0 and the loop spins forever, doing a full refit and score each iteration.
- **Negative bandwidth.** When `b0 < 1` and b0 already meets the threshold, the same path drives `bandwidth_` below 0.
- **Final value is never tested.** When `end_next` fires, the loop sets `tune=False` and *then* still runs `self.bandwidth_ += bandwidth_step` (`kde.py:186-198`). So the returned bandwidth is one step beyond the last evaluated one. The search also stops at the first fail after two OKs, so it never refines.
- **`start_bandwidth` is ignored.** It is assigned (`kde.py:173-174`) and never used.
- **Scale dependence.** `bandwidth_step=1` is in absolute data units, so the cost and accuracy depend on the data's scale.
- **Weights are dropped.** The refits (`kde.py:183`, `200`) call `fit` without `sample_weight`, and the hold-out split ignores weights.
- **Inconsistent state on failure.** If an exception occurs, the estimator is left fitted on the 80% train split.
- **API.** The method returns `None` rather than `self`, and uses `== None`.

Evidence (E10, Epanechnikov, 1000×2 N(0,1) data):

| case | result |
|---|---|
| start bw=3.0 | **TIMEOUT**: 3512 iterations in 20 s, bw stuck at 2.0, step 0.0 |
| data std 0.1, start bw=0.3 | `bandwidth_ = -0.7`, then hangs |
| start bw=0.05 | evaluated 0.05→1.05→0.55→0.30→0.55, **returned 0.80** (best tested OK: 0.55; threshold between 0.30 and 0.55) |
| start "scott" 0.316 | last tested OK 0.379, returned 0.41 |
| `start_bandwidth=5.0` | identical trajectory to no argument (ignored) |
| data ×100, bw=0.5 | 39 full refits (unit-step climb) |
| fitted with `sample_weight` | after the call `tree_.sample_weight is None` |

Why it matters: in an automated synthetic-data pipeline, a hang blocks the job. A negative or over-wide bandwidth gives an oversmoothed sampler and moves the "goldilocks" fidelity/privacy trade-off without warning. Lost weights silently change the target distribution.

Fix:
- Replace the search with a bracketed bisection on h. The hold-out −inf fraction is monotone non-increasing in h for compact kernels. Bracket with `[h_lo, h_hi]`, starting from `start_bandwidth` or the "nigh" estimate, and double `h_hi` until the threshold is met. Bisect to a relative tolerance and cap iterations. Return the smallest *tested* h that meets the threshold.
- For compact kernels you don't need to refit at all. The −inf fraction at bandwidth h is `mean(dist_to_nearest_train(ho) >= h)`, so the threshold solution is just `np.quantile(nn_dist_ho, 1 - thr)` from one KDTree query.
- Keep and reuse `sample_weight`. Validate h > 0. Return `self`.

### H1. High: data stored as float32
`kde.py:7, 152-157` (main:9, 132-139). sklearn's own `fit` uses float64.

`X` is cast to float32 before the tree is built. The tree upcasts it back to float64, but the rounding is already done. `fitted_data` is kept as float32, and `sample()` draws its centres from `tree_.data`.

Evidence (E9):
- Data `1e6 + N(0,1)`: only **61 of 200** values remain distinct. Log-densities differ from sklearn by up to 0.008 nats, e.g. −1.084 vs −1.078.
- Unix timestamps (1.7e9 + U(0, 1 day)): 349 of 500 values distinct, **max error 63.9 s**.
- Standardized data: log-density difference about 1e-7 (E17), which is harmless.

Why it matters: any unscaled column (timestamps, IDs, monetary values, sensor offsets) is quantized before both scoring and sampling, so synthetic samples are centred on rounded data. "nigh" distances are computed on raw float64 X, but `nigh_bandwidth` refits on float32 `fitted_data`, so the two disagree.

Fix: `DTYPE = np.float64`, or drop the override and match sklearn.

### H2. High: per-dimension (array) bandwidth: `sample` works, `score_samples` fails
`kde.py:48` (constraint `"array-like"`), `kde.py:149-150`, `kde.py:238-239`, `kde.py:243-257`. `score_samples` is inherited from sklearn and passes `h=self.bandwidth_` to `tree_.kernel_density`.

Evidence (E6):
- `bandwidth=[0.3, 0.5]`: `sample()` returns shape (5, 2), but `score_samples()` raises `TypeError: must be real number, not list`.
- A wrong-length bandwidth is only caught by a numpy broadcast error inside `sample`; nothing validates it at `fit`.
- The anisotropic Epanechnikov sample std per dimension is [0.0409, 0.8144], vs the theoretical h/√(d+4) = [0.0408, 0.8165]. So the sampler itself is a correct ellipsoidal product-scaled kernel.

Why it matters: the pipeline can generate samples from a density it cannot score, so the log-density filtering and acceptance steps used to build the "goldilocks zone" cannot be applied consistently.

Fix: support per-dimension bandwidths by whitening.
- At `fit`, store `self._scale = h` (shape (d,)) and build the tree on `X / h` with internal bandwidth 1.
- Override `score_samples`: `super-score(X / h) - np.log(h).sum()`.
- `sample`: draw in the whitened space and multiply by h, which is what it already does.
- Validate that `h.shape in {(), (d,)}` and that `h > 0` at fit time.

### H3. High: "scott"/"silverman" ignore data scale and are Gaussian rules applied to every kernel
`kde.py:93-97` (main:73-77)

The formulas `n^(-1/(d+4))` and `(n(d+2)/4)^(-1/(d+4))` match sklearn exactly. Like sklearn, they leave out the data's standard deviation (or covariance). scipy's `gaussian_kde` multiplies by it.

Evidence (E5):
- n=1000, d=2: bw = 0.3162 for data std 1 **and** std 1000. sklearn gives the same 0.3162. scipy's per-dimension scale on the ×1000 data is about [322, 310].
- For d=2, silverman ≡ scott exactly, since n(d+2)/4 = n.
- These are Gaussian-kernel rules. In sklearn's parameterization, Epanechnikov has support radius h and per-axis std h/√(d+4) (confirmed in E3b). Using the Gaussian rule's h for Epanechnikov therefore gives a kernel 2.2× (1-D) to 3.6× (d=8) narrower than intended.
- In E-nigh, d=8: scott h=0.51 while nigh h=2.19.

Why it matters: on unstandardized features, "scott" is arbitrarily too narrow or too wide. For an Epanechnikov sampler it under-smooths, so samples hug training points (memorization). Because the support is compact, held-out points also get −inf density.

Fix:
- Compute `h_j = factor * sigma_j`, with `sigma_j = min(std_j, IQR_j/1.349)`, or whiten with the (weighted) covariance as scipy does.
- Convert to the chosen kernel's canonical bandwidth. For example, Epanechnikov: multiply the Gaussian-rule h by √(d+4), so the kernel std matches.
- With weights, use Kish's effective n.
- Document the behaviour. If sklearn-compatibility of the name matters, add `"scott_scaled"` instead.

### H4. High/Medium: `fit(y=...)` is overloaded; breaks the sklearn contract and has fragile branches
`kde.py:64, 91-154` (main:44-134)

- `y` doubles as a "reference set" for nigh (`kde.py:99-105`) and as a string "omit_refit" flag (`kde.py:91, 153`).
- `percent_ignored`, `n_init` and `approach` are `fit` kwargs rather than constructor params, so `clone`/`GridSearchCV` cannot see or tune them.

Evidence (E7):
- `fit(X, pd.Series(labels))` → `ValueError: truth value of a Series is ambiguous` (from `y == None` at `kde.py:106`).
- `fit(X, list)` → no `bandwidth_`, then `AttributeError`.
- `fit(X, ndarray_labels)` with "nigh" → silently uses the labels as points: **bw = 0.0286**.
- `fit(X, "anything")` with a numeric bandwidth → `AttributeError: no bandwidth_`.
- `approach="cv"` (a typo) → `AttributeError` later, with no validation error.
- `fit(list_of_lists)` with "scott" → `AttributeError: 'list' has no attribute 'shape'`, because the bandwidth is computed *before* `_validate_data`.

Fix:
- Ignore `y`, as sklearn does.
- Move the "nigh" parameters (`nigh_percentile`, `nigh_approach`, `nigh_reference`) into `__init__` and add them to `_parameter_constraints`.
- Use a private `_fit_tree(X, w)` helper for refits instead of the `y="omit_refit"` flag.
- Validate X (float64) first, then compute the bandwidth.

### M1. Medium: "nigh" bandwidth is O(n²) Python, ignores `metric`/weights, and sets a memorization-scale bandwidth
`kde.py:98-146` (main:78-126)

- **Cost.** "full-calculation" uses chunked brute-force loops with about n²/1000 Python iterations. Evidence (E8, d=3): n=1000 takes 0.04 s, n=4000 takes 0.48 s (quadratic, so roughly 5 min at n=100k). `KDTree(X).query(X, k=2)[:,1]` followed by the 99th percentile gives the **identical** value (0.82828 / 0.60009) in 0.001–0.005 s.
- **Metric.** It always uses Euclidean distance. `metric="manhattan"` still gets a Euclidean bandwidth.
- **Duplicates.** Distance-0 pairs are masked to inf, so duplicates take the next distinct neighbour. This also hides genuine cross-set duplicates in "cross-validation".
- **Cross-validation code.** That branch shadows the loop variable `i` (`kde.py:113` and `119`). This is harmless only because the `range` iterator resets it. It averages 25 percentiles and costs n_init× more (0.15 s at n=1000).
- **The `y` reference path** builds a full `n_y × n_X × d` tensor (`kde.py:104`), which is a memory blow-up.
- **Design.** h ≈ the 99th percentile of nearest-neighbour distances, so Epanechnikov samples land as close to training points as real points sit to each other. Evidence (E-nigh, n=3000): in d=2, the median distance from a sample to the nearest train point is 0.032, vs a train-train NN median of 0.033. **62% of samples** are closer to some training point than that point's own nearest real neighbour. In d=8 the figure is 40%.

Why it matters: in a synthetic-data "goldilocks" setting this is effectively the lower (privacy-risk) edge of the zone. It should be a deliberate, documented choice, checked with an authenticity metric.

Fix: use `self.tree_.query(X, k=2)`, which honours `metric`. Use a weighted percentile when weights are given. Document what the 1% means. Consider expressing the bandwidth as a multiple of the NN-distance quantile.

### M2. Medium (inherited from sklearn): Gaussian tail log-densities wrong in higher d; cosine normalization wrong for d≥2
These come from sklearn's `tree_.kernel_density`/`_log_kernel_norm`. Evidence (E13/E7, n=300, h=0.5, queries at data+3):

| d | brute-force logsumexp | sklearn kd_tree (bf=True) | tim kd_tree (bf=True) |
|---|---|---|---|
| 5 | −57.31 | −50.94 | −51.02 |
| 10 | −106.32 / −120.51 / −126.10 | −54.56 / −51.93 / −65.25 | −55.46 / −52.90 / −63.89 |
| 50 | −903.43 / −871.05 | −151.71 / −121.02 | −903.43 / −121.03 |

- The error depends on algorithm, `breadth_first` and float32 vs float64, so results are not even stable between tim and sklearn.
- Near-data queries are exact.
- Epanechnikov is exact: worst error 3.7e-8 at d=20 and d=50 over all 4 tree configs (E8).
- Cosine: ∫ = 1.0000 in 1-D but **0.3634 in 2-D** (E1). The constraint accepts cosine; `sample` rejects it.

Why it matters: for outlier and goldilocks filtering on Gaussian log-density in d≥5, low-density points are scored too high, so outliers pass. This is an upstream issue, but the wrapper exposes it.

Fix: for `kernel="gaussian"` (or whenever exactness matters), override `score_samples` with a chunked brute-force `logsumexp` (`cdist` in blocks, O(n·m) time, O(block·n) memory) or a log-space-safe path. Reject `cosine` for d>1, or fix the constant.

### M3. Medium: no boundary/support handling; degenerate columns are smeared
`kde.py:202-258`
- E16: data U[0,1] in 1-D, Epanechnikov h=0.2 → **7.7%** of samples fall outside [0,1].
- E14: a constant column (value 7.0) with h=0.3 → sampled std of **0.114** in that column. The density is still finite because the kernel is isotropic in 3-D.

Why it matters: synthetic records with negative counts, out-of-spec values, or varying "constant" fields. Downstream spec checks (e.g. `SpecScaler.return_stats`) will flag them, and they distort precision/recall.

Fix: a per-dimension bandwidth of 0 for zero-variance columns (requires H2), or drop them and re-attach. Optional `bounds=` with reflection (density: reflect the data; sampling: reflect samples) or rejection/clipping, documented.

### M4. Medium: tests don't test correctness
`tests/test_smoke.py:15-28` only asserts finiteness, `bandwidth_ > 0` and same-seed reproducibility. None of the bugs above would fail CI.

Fix: add property tests:
- ∫exp(score)=1 on a grid (1-D/2-D);
- brute-force agreement;
- radial KS sampler-vs-score for each kernel;
- `nigh_bandwidth` termination with a timeout;
- array-bandwidth round-trip.

### L1. Low: smaller API and consistency issues
- `sample` docstring (`kde.py:205`) still says "only gaussian and tophat", but it also supports linear, exponential and epanechnikov.
- `fitted_data` is a public attribute with no trailing underscore, duplicates `tree_.data` (2× memory), and is float32.
- Gaussian `sample` uses `rng.normal(data[i], self.bandwidth_)` (`kde.py:239`) without the `np.asarray` path. It works for lists by broadcasting, but there is no shape check.
- scott/silverman use raw n even with weights.
- `random_state=None` uses the global numpy RNG. This matches sklearn, and same-seed reproducibility is verified (E15).
- Weighted sampling is correct (E12: P(x>2.5) = 0.1003 sampled vs 0.1000 from the score). Zero-weight points are never sampled (E12).

### What PR #1 changed in kde.py (verified)
1. Replaced `from . import *` with explicit imports. Defines `TREE_DICT` locally, because sklearn no longer exports it from `_kde`.
2. Added the `_validate_data` shim (sklearn ≥1.6 `validate_data`) and the `ensure_non_negative`/`only_non_negative` shim.
3. `sample()` no longer overwrites `self.bandwidth_` (main:222-225). Verified: a main-style `bandwidth_ = np.array([h])` makes `score_samples` raise `TypeError: only 0-dimensional arrays can be converted to Python scalars` under numpy 2.x. So on main, any `sample()` followed by `score_samples()` with a non-gaussian kernel was broken. The PR fixes this.

There are no changes to the bandwidth rules, `nigh_bandwidth`, dtype, or sampler math, so C1, H1–H4 and M1–M3 are all present on both main and the PR.

---

## Other modules (brief)

1. **copulas `_vine_copula_sample` produces independent columns** (`copulas/copulas.py:313-374`). Each `z` is drawn fresh from a bivariate normal and is never conditioned on `samples[:,0]`, so there's no h-function. Evidence: real Spearman ρ(a,b) = 0.893, vine synthetic = **−0.034**. It is also a per-row Python loop. Fix: use the conditional `z_i = ρ z_0 + √(1−ρ²) ε`, or proper h-functions.
2. **The Gaussian copula fits Pearson correlation on standardized raw data, not normal scores** (`copulas.py:89-92`). For skewed marginals the dependence is attenuated: 0.852 vs 0.893 in that test. Fix: compute correlation on `norm.ppf(rank/(n+1))`.
3. **The copula's empirical quantile only resamples observed values** (`copulas.py:215-238`). 100% of synthetic values are exact copies of real values. That is a privacy and authenticity issue for synthetic data, and there's no interpolation.
4. **Copula `fit` mutates the caller's ndarray in place** when filling NaN (verified: the input became `[[1,3.5],…]`). It also reseeds the global `np.random`.
5. **alpha_beta: authenticity indexing bug** (`syn_data/alpha_beta_prec_recall.py:473`). `real_to_real[real_to_synth_args]` indexes real-point NN distances with *synthetic* indices. If n_synth > n_real the resulting IndexError is swallowed by a bare `except` and the function returns `None`. The bug is inherited from `new_alpha_beta.py:70`.
6. **alpha_beta: the embedding is unused for alpha-precision, beta-coverage and authenticity.** `compute_alpha_precision(X, Y, real_embedding)` (`:526`) works on raw X/Y around the embedding centre `ones(d)` (`:505`), so the trained one-class network is wasted for those metrics.
7. **alpha_beta: `SoftBoundaryLoss` overwrites its own result** (`:120-124`). R is ignored, and the R update is commented out (`:265`).
8. **alpha_beta: CUDA device mismatch.** The model goes to cuda when available (`:191-197`), but `embed_data_numpy` feeds CPU tensors and calls `.numpy()` (`:554-556`).
9. **alpha_beta: PR #1 removed `torch.manual_seed(1)` at import** and added no seed parameter. Metrics are now non-reproducible run to run. Module-level `params`/`hyperparams` dicts are also mutated on each call.
10. **gan WGAN mode is broken** (`gan/gan.py:181-184, 205-221, 312-364`). The labels are 1/0 and the loss is `mean(y_true*y_pred)`, so the critic loss ignores fakes and both networks minimize their scores. It should be `mean(D(fake)) − mean(D(real))` for the critic and `−mean(D(fake))` for the generator, typically with RMSprop or a gradient penalty. Also, `generate()` sets `eval()` and never restores `train()`, and `load` uses `torch.load(weights_only=False)`, which unpickles arbitrary code.
11. **utils: `bool = [False, True]` is exported in `__all__`** (`utils.py:65`, `_API`). `from tim_utils.utils import *` therefore shadows the builtin (verified: `bool(1)` → `TypeError: 'list' object is not callable`).
12. **utils `SpecScaler._tighten_specs('relative')`** (`utils.py:206-208`) computes `upper` from the already-tightened `lower`. Spec lookup is by substring and picks the longest match. Broad `except` blocks print and return NaN, so columns go unscaled silently. `clip()` shells out to the Windows `clip` binary.

---

## Experiments run

| ID | What | Result |
|---|---|---|
| E1 | ∫exp(score_samples) on grids, h=0.7, 1-D (3 pts) and 2-D (4 pts) | gaussian, tophat, epan, exp, linear: 1.000 (tophat 1.0002/0.998, grid edge effect); **cosine 2-D: 0.3634** |
| E2 | log-density vs brute-force numpy KDE with exact d-dim normalizers, n=50, h=0.8, d=1,2,5 | max abs err ≤3.6e-7 (float32 residual); tophat 9e-16 |
| E3/E3b/E3c | radial KS of `sample()` radii vs `exp(score_samples)`-derived and analytic CDFs; d∈{1,2,3,5,10}, 4 seeds; then n=300k | 20k: p-values consistent with uniform (median 0.24–0.59); 300k: gaussian d5 p=0.58, tophat d5 0.67, exponential d10 0.65, epan d8 0.93 → samplers correct |
| E3b | anisotropic epan `bandwidth=[0.1,2]` per-dim std | [0.0409, 0.8144] vs theory [0.0408, 0.8165] |
| E5 | scott/silverman on data ×1 vs ×1000 | 0.3162 both (sklearn same); scipy scale ≈ [322, 310] |
| E6 | list bandwidth: score/sample | `score_samples` TypeError; `sample` OK; wrong length → broadcast error |
| E7 | `fit` input/`y` edge cases | Series y → ValueError; list y / string y / approach typo → missing `bandwidth_`; ndarray labels → bw 0.0286 silently; list X + scott → AttributeError |
| E8 | nigh vs KDTree k=2 (d=3) | identical values; 0.04 s/0.48 s (n=1k/4k) vs 0.001/0.005 s; CV n=1000: 0.15 s |
| E9 | float32 storage | 1e6+N(0,1): 61/200 distinct; logdens Δ up to 0.008; timestamps: max err 63.9 s |
| E10a–f | `nigh_bandwidth` traces | hang at bw0=3 (3512 iters/20 s); bw → −0.7 at std 0.1/bw0 0.3; returns 0.80 with 0.55 best tested; `start_bandwidth` ignored; ×100 data: 39 refits |
| E11 | weights through `nigh_bandwidth` | `tree_.sample_weight` None afterwards |
| E12 | weighted sample vs score | P(x>2.5) 0.1003 vs 0.1000; zero-weight never sampled |
| E13/E7 | gaussian high-d tail accuracy | errors up to ~780 nats (d=50), config-dependent; same in plain sklearn |
| E8b | epan accuracy d=20,50 across 4 tree configs | ≤3.7e-8 |
| E14 | constant column, epan h=0.3 | sampled std 0.114 in constant column |
| E15 | `random_state` reproducibility | identical draws for the same int; global seed honoured |
| E16 | U[0,1] data, epan h=0.2 | 7.7% of samples outside [0,1] |
| E-nigh | memorization check, n=3000 | d=2: 62%, d=8: 40% of samples closer to a train point than its real NN |
| main-fix | main-style mutated `bandwidth_` then score | TypeError (PR fix confirmed) |
| copula | Spearman on exp-transformed correlated normals | real 0.893; gaussian 0.852; **vine −0.034**; 100% copied values; input mutated |
| utils | `from tim_utils.utils import *; bool(1)` | TypeError (builtin shadowed) |
| pytest | repo test suite | 38 passed (no correctness assertions for KDE) |
