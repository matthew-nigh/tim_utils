# Alpha-precision implementations: is SDRI the best, and was raw-data scoring an error?

Date: 2026-12-28. Review only: no repository file was modified, committed or pushed. Scripts are in `/workspace/alpha-review-dec28/scripts/` and raw results in `/workspace/alpha-review-dec28/results/`. Python: tu-venv (numpy, torch CPU, scikit-learn).

Abbreviations:
- TU-old = tim_utils `alpha_beta_prec_recall.py` at 191a882.
- TU-new = tim_utils `new_alpha_beta.py`.
- OFF = official `metrics/evaluation.py` plus `representations/`. OFF_OC is the official embedded pass (4x32 net, 1000 epochs, centre ones).
- SDRI = SynDataRealImpact `alpha_beta_prec_recall.py` with its defaults (2x200 net, 20 epochs, first 80% of rows, centre ones).
- vds = `vds_implementation.py`, the extra fifth implementation.
- RAW-mean = the official raw pass: TU-new on raw data with centre = mean(X).
- dA = Delta-alpha (integrated alpha-precision; 1 is ideal). "gap" = dA(good) - dA(bad).

## Summary

**Q1. Is SDRI the best alpha-precision implementation? Only partly.**
- **Where SDRI is best:**
  - It is the best of the four originals as an implementation of the paper's *embedded* method. It is the only one that runs the official embedded pass end to end. Given the same net it is bit-identical to the official code, and I re-checked that its `compute_metrics` equals its net plus `compute_alpha_precision` (`results/checks.json`).
  - Its 20-epoch default avoids the collapse that the official 1000-epoch setting hits on standardized real data. OFF_OC scores even the good sample at about 0 on wine and breast cancer.
  - It beats TU-old on almost every dataset.
- **Where SDRI is not best:**
  1. **Accuracy.** RAW-mean (the official raw pass, on standardized data) separated good from bad synthetic data better than SDRI on every dataset except the paper's bimodal toy. It is also far closer to the exact answer wherever I could compute one:
     - Error against the true-density oracle on Gaussians is 0.003 for RAW-mean and 0.04-0.20 for SDRI.
     - On the bimodal toy SDRI is better on gaps and roughly tied on oracle error.
  2. **Stability.** SDRI's number depends on choices nothing in the code calibrates:
     - Epoch count. Wine good-sample dA is 0.89 at 20 epochs, 0.68 at 100 and 0.25 at 300.
     - Seed. On 1D N(5,1) the shift gap ranges from -0.01 to +0.43 across seeds.
     - Row order, because the 80% split is not shuffled.
     - Scale and offset. The notebook's "+5" workaround cuts SDRI's mean gap on wine from 0.60 to 0.24 and on 4D correlated data from 0.26 to 0.14.
  3. **Other metrics.** SDRI keeps the official authenticity bug, a bare `except`, and "beta" that is really beta-coverage.

**Q2. Was scoring on raw data an error? It depends which raw scoring.**
- **TU-old (raw data, centre fixed at ones(d)): yes, an error.**
  - It exists in neither the paper nor the official code.
  - It ignores the trained net.
  - Its result depends on where the data happen to sit relative to the point (1,...,1). For example, on 4D isotropic data the narrow-sample gap falls from 0.37 to 0.19 after a +5 shift.
  - It has the smallest gaps of any implementation on nearly every dataset.
  - Matthew is right about this one.
- **Official raw pass (raw or standardized data, centre mean(X)): not a code error, but not the paper's method.**
  - The official pipeline reports this pass next to the embedded one.
  - The paper itself computes alpha-precision in an embedding: Phi is trained so that real data become an isotropic ball around c_r, and alpha-supports are balls in that space.
  - But the paper *defines* the alpha-support as a minimum-volume set. For data that are roughly unimodal and isotropic after standardization, balls around the mean are exactly those sets. There RAW-mean was the most accurate and most stable estimator I tested.
  - It fails where that assumption fails: correlated features, multimodal data and unscaled features. The current embedded nets do not reliably fix those cases either.

**Disagreement with Matthew.**
- Agreed: TU-old's raw scoring is an error, and SDRI is better than TU-old.
- Not agreed: that SDRI is "the best" overall, or that raw scoring as such is wrong. On these tests the simple official raw pass is a stronger and steadier estimator than SDRI as shipped. SDRI's embedding adds value only on symmetric multimodal data near the origin. And SDRI shares the authenticity and beta defects of every original.

## Side-by-side

| | TU-old | TU-new | OFF | SDRI | vds (extra) |
|---|---|---|---|---|---|
| Space for alpha | raw (`alpha_beta_prec_recall.py:533`) | caller's choice | `_OC`: Phi; raw pass: raw | Phi (`SDRI:442-444`) | Phi, cross-fitted (`vds_bias.py:737-748`) |
| Centre | ones(d) in raw space (`:512`, `:427`) | `emb_center` argument (`new_alpha_beta.py:20,23`) | `_OC`: ones (`main_tabular.py:513`); raw: mean(X) (combined.py:116-117, earlier report) | ones in Phi space (`SDRI:440,522`) | ones (`:259`) |
| Matches the paper's space | no | only if caller embeds | `_OC` yes; raw pass no | yes | yes |
| Translation invariant | no | yes with centre = mean | raw yes; `_OC` no | no | no |
| Net / epochs / split | 2x200, 100 ep, all rows (used only for `beta_recall`) | n/a | 4x32, 1000 ep, all rows | 2x200, **20 ep, first 80%, unshuffled** (`:234-236,502-515`) | 2x200, early stopping on by default despite the docs (`:121-127`) |
| Seed | none | n/a | at import (`networks.py:46`) | at import (`SDRI:26`) | `random_state` |
| Authenticity | bug (`:480`), bare except gives None (`:479-483`) | bug (`:77`), raises IndexError | bug (`evaluation.py:80`) | bug (`:490`), bare except (`:489-493`) | fixed definition (`:546-573`), but the cross-fit uses only half of X (`:748`) |
| "beta" | coverage | coverage | coverage (named so) | coverage, saved as "beta" (`calculate_alpha_beta.py:57`) | Eq. 9 recall |
| Integral | rectangle | rectangle | rectangle | rectangle | trapezoid (`:576-584`) |

## What the paper says about the space

- Sec. 2.2 (clean text lines 191-195): "the evaluation pipeline starts by embedding Xr and Xg into a meaningful feature space through an evaluation embedding Phi, and evaluating E on the embedded features".
- Sec. 4 (lines 306-345):
  - Phi is trained "to cast Sr into a hypersphere ... and cast the distribution Pr into an isotropic density concentrated around the center c_r".
  - The alpha-support is then estimated as the ball B(c_r, r_alpha), with r_alpha the alpha-quantile of ||Phi(X_r,i) - c_r|| (lines 332-344).
- The *definition* is the minimum-volume set S^alpha (Eq. 2, around lines 183-188). Sec. 3.1 uses "Pr ... to refer to distributions over raw and embedded features interchangeably" (line 176). Balls are the estimator, and they are valid only when the space makes the density isotropic.
- App. D.4.2 (lines 855-856, 887-891): Deep SVDD without bias, "to mitigate hypersphere collapse"; 80/20 split tuned on validation loss; c = 1 for tabular data; 3x32 net, d_z = 25.

So fidelity has two parts. Procedural fidelity (embed, then balls around c = 1) is best in SDRI, OFF_OC and vds. Fidelity to the quantity being estimated, the minimum-volume sets, I measured directly against an oracle; see E1.

## Method

- Real n = 500 for Gaussians. Wine (n = 89) and breast cancer (n = 284): a random half is real, and the synthetic variants are built from the other half. Seeds 0-4, data seed 1000 + seed, torch seeded before each fit.
- Synthetic variants:
  - good: fresh draw, or held-out rows + 0.1 sd noise
  - narrow: centre + 0.5 x deviation
  - wide: centre + 2 x deviation
  - shift1sd: +1 sd on feature 0
  - outliers20: 20% of rows at 5 sd
  - collapsed10: 10 points repeated with 0.05 sd noise
  - memorized: training rows + 0.01 sd noise
  - decorrelated: columns permuted independently
  - bimodal only: "gap" (a single mode in the middle, variance matched) and "onemode"
- Preprocessing: none, std (z-score using real statistics), std5 (z-score + 5, as in `vds_metrics.py:154-156,379-381`), x10.
- ORACLE: the same Delta-alpha formula, but with true density level sets in place of balls: Mahalanobis distance for Gaussians, -log p for the mixture. It is available for synthetic data only.
- Extra estimators (not existing code):
  - RAW-std = RAW-mean on z-scored data.
  - RAW-white = Mahalanobis distance using the sample covariance.
  - SDRI-100all = SDRI's net with 100 epochs on all rows.
- Sanity checks (`results/checks.json`):
  - TU-old `compute_metrics` equals the core on raw data with centre ones, identically for torch seeds 0 and 7.
  - SDRI `compute_metrics` equals its net plus `compute_alpha_precision` (dA 0.96698 both ways).
  - vds copy versus the original: see "vds (extra)".

## Evidence

### E1. Gaussians: gaps (narrow / wide / shift) and error against the oracle (prep none, 5 seeds)

Each cell is the mean gap over seeds. "err" = mean |dA - dA_oracle| over all variants.

| | 1D mu=0 | err | 1D mu=5 | err | 4D iso | err | 4D corr (narrow/wide/shift/decorr) | err |
|---|---|---|---|---|---|---|---|---|
| ORACLE | .37/.38/.25 | 0 | .37/.38/.25 | 0 | .75/.76/.14 | 0 | .75/.76/.51/.69 | 0 |
| TU-old | .13/.23/.23 | .069 | .17/.18/.49 | .114 | .37/.58/.09 | .088 | .11/.33/.04/.18 | .260 |
| RAW-mean | **.37/.38/.26** | **.003** | **.37/.38/.26** | **.003** | **.75/.76/.15** | **.003** | .55/.55/.18/.19 | .160 |
| RAW-white | same as RAW-mean | .003 | same | .003 | same | .005 | **.75/.76/.50/.68** | **.004** |
| OFF_OC | .28/.14/.03 | .086 | .35/.38/.16 | .018 | .29/.36/.02 (good .52) | .244 | .38/.39/.15/.34 (good .62) | .115 |
| SDRI | .33/.08/.07 | .083 | .22/.34/.31 | .044 | .67/.56/-.01 | .057 | .54/.18/.18/.23 | .204 |
| SDRI-100all | .28/.14/.03 | .086 | .35/.37/.16 | .019 | .67/.58/-.01 | .060 | .67/.58/.20/.51 | .098 |
| vds | .25/.14/.03 | .093 | .32/.35/.11 | .040 | .63/.52/-.01 | .073 | .59/.41/.12/.34 | .172 |

Readings:
- **The fold at mu = 0.** It confirms the Dec 20 finding (`four-impl-comparison.md`, E-A). Every embedded net nearly misses wide (gap 0.08-0.14 against 0.38) and shift (0.03-0.07 against 0.25) at mu = 0. SDRI does flag the narrow sample, but the earlier signed-area analysis shows that is for the wrong reason (it looks outlying, sA < 0).
- **At mu = 5** the converged nets (OFF, SDRI-100all) come close to the oracle. SDRI at 20 epochs does not. Per seed, its narrow dA is 0.58-0.81 and its shift dA 0.55-0.98; seed 3 misses the shift entirely (`main_raw.csv`). This confirms "uneven across seeds".
- **On correlated 4D data** plain RAW-mean misses the decorrelated sample (0.19 against 0.69). The longer-trained SDRI net does better (0.51). Whitening is near-perfect on Gaussians, but see E3 for real data.
- TU-old's shift gap at mu = 5 (0.49) is an over-penalty, not a strength: it is twice the oracle's.

### E2. Paper's mode-resolution toy (App. D.5.2): X ~ .5N(-2,1) + .5N(2,1)

| gap | narrow | wide | shift1sd | gap (single mode) | onemode (should be ~0) | err |
|---|---|---|---|---|---|---|
| ORACLE | .22 | .56 | .56 | .18 | -.03 | 0 |
| TU-old | .38 | .48 | .02 | .08 | **.40** | .150 |
| RAW-mean | .61 | .54 | .26 | .18 | .00 | .086 |
| OFF_OC | .54 | .45 | .57 | .28 | -.01 | .067 |
| SDRI | .51 | .39 | .46 | .25 | .00 | .079 |
| SDRI + std5 | .34 | .46 | .27 | .08 | **.38** | .118 |
| vds | .51 | .38 | .55 | .26 | .00 | .070 |

- This is the one setting where the embedding helps. Folding at 0 happens to suit a symmetric two-mode distribution centred at 0. The embedded nets catch the shift (0.46-0.57 against 0.26 for raw) and have slightly lower oracle error.
- The "+5" workaround removes that advantage. SDRI then nearly misses the single-mode sample (0.08) and falsely penalises mode dropping (0.38), which alpha-precision should not do.
- RAW-mean over-penalises narrow (0.61 against 0.22).

### E3. Real tabular data (wine d = 13, breast cancer d = 30): good dA, then gaps

Format: good dA, then gaps narrow / wide / outliers20 / decorrelated (decorrelated for breast cancer only).

| | wine std | wine std5 | wine none | bcancer std | bcancer std5 | bcancer none |
|---|---|---|---|---|---|---|
| TU-old | .90; .41/.77/.05 | .90; .16/.19/.00 | .89; .12/.24/-.01 | .96; .42/.69/.02/.24 | .96; .20/.20/.03/.34 | .95; .24/.24/.01/.11 |
| RAW-mean | .89; **.88/.90/.12** | (same as std) | .91; .37/.46/.00 | .94; **.74/.75**/.06/.27 | (same) | .95; .41/.43/.01/.11 |
| RAW-white | .74; .62/.75/.12 | (same) | (same) | **.13; broken** | | |
| OFF_OC | **-.02 (collapsed)** | .76; -.08/.42/.08 | .88; .12/.55/.03 | **.00 (collapsed)** | .85; .06/.48/.10/.54 | .53; .02/.43/.09/.51 |
| SDRI | .89; .77/.91/.12 | .93; **.26/.43**/.04 | .89; .13/.12/-.02 | .95; .67/.70/.03/.24 | .96; .44/.54/.02/.30 | .94; .22/.15/.08/.41 |
| SDRI-100all | .67; .69/.70/.12 | .88; .33/.61/.09 | .84; .38/.63/-.01 | .80; .75/.77/.07/.31 | .92; .41/.61/.05/.29 | .83; .23/.66/.16/.74 |
| vds | .93; .78/.84/.05 | .94; .49/.58/.03 | .90; .32/.49/.01 | .95; .71/.72/.02/.11 | .95; .43/.58/.04/.22 | .82; .20/.62/.14/.68 |

- On standardized real data, RAW-mean is at least as good as SDRI on narrow, wide and outliers.
- SDRI as the notebook actually runs it (std5) is clearly worse: its narrow gap drops from 0.77 to 0.26 on wine.
- On unscaled breast cancer, the embedded nets detect decorrelation better (0.41-0.74 against 0.11), but they miss narrow (0.20-0.23).
- Whitening breaks on breast cancer: near-collinear features make the noise of the good sample look extreme.
- The shift1sd variant (one feature out of 13 or 30) went undetected by everyone (gaps ≤ 0.09; see `main_summary.csv`).

### E4. Sensitivity to preprocessing (mean gap over the "should-detect" variants; misses = worst-seed gap < 0.05)

From `results/aggregate.csv`. An asterisk means the good sample scores below 0.8.

| data | prep | TU-old | RAW-mean | OFF_OC | SDRI | SDRI-100all | vds |
|---|---|---|---|---|---|---|---|
| 4D iso | none / std5 | .29 / .19 | .46 / .46 | .20* / .22 | .35 / **.12 (3 misses of 4)** | .35 / .22 | .32 / .22 |
| 4D corr | none / std5 / x10 | .15 / .13 / .32 | .33 / .33 / .33 | .27* / .24 / .18* | .26 / .14 / .40 | .43 / .15 / .43 | .32 / .19 / .39 |
| wine | none / std / std5 | .12 / .41 / .12 | .28 / .63 / .63 | .23 / .01* / .14* | .08 / .60 / .24 | .33 / .50* / .35 | .27 / .56 / .37 |
| bcancer | none / std / std5 | .15 / .34 / .19 | .24 / .46 / .46 | .26* / .02* / .29 | .21 / .41 / .33 | .45 / .48 / .34 | .41 / .39 / .32 |
| 1D N(5,1) | none / x10 | .23 / .23 | .30 / .30 | .27 / .27 | .26 / .23 | .27 / .27 | .24 / .20 |

- RAW-mean is invariant to translation and to uniform scaling. It still needs standardization when features have different units (wine none .28 against std .63).
- Every embedded variant changes with preprocessing.
- At x10 (data around 50), SDRI's 1D scores are *identical* to TU-old's. With a bias-free net and all-positive inputs, Phi(x) = x Phi(1), so the distance to c is monotone in x, as it is for TU-old. Twenty epochs cannot rescale the net.
- Caution: a larger gap is not automatically better; RAW-mean over-penalises narrow on the bimodal toy, for example. Where an oracle exists, use the err column in E1/E2.

### E5. Training length, split and row order (SDRI's net, `results/epochs_summary.csv`)

Values are good dA and narrow gap, with train_prop 0.8. Up to 100 epochs, train_prop 1.0 differs by ≤ 0.04. At 300-1000 epochs, all-rows training collapses further on real data (wine good dA 0.09 at 300 epochs, -0.03 at 1000).

| epochs | 1D N(5,1) | 4D corr std5 | wine std | bcancer std | wine median distance to c |
|---|---|---|---|---|---|
| 10 | .96; .17 | .96; .12 | .91; .82 | .94; .70 (wide gap only .20) | .93 |
| **20 (SDRI)** | .96; .22 ± .10 | .95; .22 ± .10 | .89; .77 ± .10 | .95; .67 | .54 |
| 50 | .96; .30 | .95; .29 | .85; .85 | .92; .83 | .41 |
| 100 | .96; .35 | .95; .21 | .68; .68 | .78; .71 | .27 |
| 300 | .96; .35 | .95; .11 | .25; .26 | .29; .25 | .06 |
| 1000 | .96; .35 | .94; .09 | .20; .21 | .18; .14 | .01 |

- On Gaussians shifted by +5, more training helps until it converges to the raw answer (0.35). On standardized real data the embedding collapses after about 100 epochs, and good synthetic data then score 0.2.
- No single epoch count works everywhere. The paper's rule (pick the epoch with the lowest validation loss) favours compactness, which drives towards collapse; the vds docstring makes the same point (`vds_bias.py:121-126`).
- So SDRI's 20 epochs work as an untuned early stop: good on real data, under-trained on shifted Gaussians.
- Row order: sorting X by column 0 before SDRI's unshuffled 80% split moved the wine narrow gap from 0.77 ± 0.10 to 0.67 ± 0.14 and good dA from 0.89 to 0.86 (`results/roworder_summary.csv`). That is smaller than the 0.92-0.93 move reported earlier for iris (`syndata-real-impact-comparison.md`), but the same direction of risk.

### E6. Authenticity and beta (other parts of "best")

Authenticity on breast cancer, std prep (good / memorized):

| | official formula (TU-old, TU-new, OFF; raw) | SDRI (Phi) | paper definition, full X (raw) | vds (cross-fit) |
|---|---|---|---|---|
| good | .515 | .479 | .643 | .574 |
| memorized | .000 | .000 | .000 | **.277** |

- All four originals give a different number from the paper's definition on the same data (0.515 against 0.643). The bug itself (order dependence, IndexError or None) is documented in `alpha-beta-comparison.md` E4 and `official-vs-syndata-real-impact.md` O1; I did not re-derive it.
- vds fixes the definition, but its `cross_fit=2` path checks synthetic rows against only the held-out half of X (`vds_bias.py:748`). So roughly half of the memorized copies count as authentic (0.27-0.31 under all three preps).
- My 1D memorization test is not informative: 0.01 sd noise exceeds the nearest-neighbour spacing at n = 500.
- Beta, prep none (`results/beta.csv`): the originals' coverage scores good samples at 0.19-0.51 and narrow ones at about the same level (1D: good 0.48, narrow 0.53). vds Eq. 9 recall gives good 0.89-0.96 and narrow 0.32-0.66. The SDRI driver saves coverage under the name "beta" (`calculate_alpha_beta.py:57`).
- Other defects:
  - bare `except` blocks: `SDRI:492`, TU-old `:482`
  - module-level seeding: `SDRI:26`, `networks.py:46`
  - SDRI `.detach.cpu()` crash in the OneClass validation path (`SDRI:294`)
  - `compute_metrics` mutates the global `params`/`hyperparams` dicts (`SDRI:518-522`)
  - the vds early-stopping default contradicts its own docs (`:121-127`)

### vds (extra)

- **The copy is faithful.** `copies/vds_bias.py` has two marked edits, not one: the `_BIAS` switch (`:99`, used at `:152-159`) and a numpy-2.5 import shim for `np.trapz` (`:101-102`).
  - The original file is gone, so I could not diff it.
  - Functionally, with `_BIAS = False` the copy reproduced the original's earlier outputs bit for bit (g1_mu0, seeds 0-1: same best epochs 5 and 16, same dA for good, narrow and wide; `results/checks.json`).
- **Alpha-precision.** It behaves like SDRI with somewhat better stability: it folds at mu = 0, and +5 helps in 1D but hurts on wine.
- **Other metrics.** It is the only implementation with Eq. 9 beta-recall and the corrected authenticity definition, but has the cross-fit authenticity leak described in E6.

## Recommendation (review only, no code changes made)

1. **Do not crown SDRI as-is.** Use one metric core (TU-new, which is the official function) and report two passes, as the official pipeline does:
   - **embedded**: SDRI's three `###TESTING` lines, the paper-style pass
   - **raw, standardized, centre mean(X)**: the official raw pass

   Label which is which. When the two disagree, that disagreement is itself diagnostic: correlation or multimodality, which the raw pass misses, or embedding trouble.
2. **Retire TU-old's raw-with-centre-ones path.** It is the one clearly wrong scoring: it should either embed (as SDRI does) or use centre = mean.
3. **If the embedded pass is kept:**
   - drop the "+5" workaround in multi-dimensional use
   - report sensitivity to epochs, or choose epochs by a rule that guards against collapse (median distance to c, good-sample dA on held-out real data), not by validation loss
   - shuffle before the 80/20 split
   - pass seeds explicitly
4. **Authenticity:** use the paper/vds definition against the full real training set (not the cross-fit fold), and remove the bare excepts.
5. **Beta:** call it beta-coverage, or adopt vds's Eq. 9 recall.
6. **Keep these oracle tests** (`scripts/exp.py`) as regression checks for any future implementation.

## Caveats

- These are small synthetic benchmarks: 5 seeds, n ≤ 500. Real "synthetic" variants are perturbations of held-out real rows, not generator output. The SDRI wafer data (d = 5031 in `vds_metrics.py`) were not available, and high-dimensional behaviour may differ.
- Gaps reward any separation, including over-penalisation. Only the Gaussian and mixture sets have an oracle.
- RAW-std, RAW-white and SDRI-100all are probes I added, not existing code.
- The OFF_OC numbers use the official classes and defaults, not `combined.py`, which is not available locally. The claim that the raw pass uses centre mean(X) (combined.py:116-117) is cited from `official-paper-comparison.md`.
- Earlier claims I relied on were re-checked where it mattered:
  - Re-checked here: the fold at 0; SDRI's unevenness at mu = 5; the collapse of the official config on standardized data; that TU-old equals the core on raw data with centre ones; the vds copy.
  - Cited, not re-run: authenticity order-dependence and the effect of adding bias (Dec 20 report).
