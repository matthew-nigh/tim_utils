# SynDataRealImpact vs the official Alaa et al. 2022 implementation

Date: 2026-12-18. No repo files were changed. This report adds the direct SDRI-vs-official comparison that `official-paper-comparison.md` lacks.

Abbreviations: **OFF** = official `metrics/evaluation.py`. **OFF pipeline** = `metrics/combined.py` `compute_metrics` as called by `main_tabular.py`. It has two passes: **OFF_OC** (embedded, centre `model.c` = 1) and **OFF raw** (centre mean(X)). **SDRI** = `SynDataRealImpact/alpha_beta_prec_recall.py`. **TU-old** = `tim_utils/syn_data/alpha_beta_prec_recall.py`. **TU-new** = `tim_utils/syn_data/new_alpha_beta.py`.

Sources: `/workspace/tim-utils-pr7/official-eval/` and the files fetched earlier into `/tmp/offc_dl/` (`metrics_combined.py`). Scripts: `/tmp/osdri/exp.py` and `exp2.py`, run with `/workspace/opus-reviews-dec8/tu-venv/bin/python`. `combined.py` cannot be imported here (it needs TensorFlow, WD, FID and PRDC), so its OC branch (combined.py:50-57, :114-119) was replicated inline in 4 lines.

## Summary

- **SDRI's code is the official code.** A whitespace-insensitive diff shows that SDRI's `build_network` (SDRI:44-105), loss classes and `OneClassLayer` (SDRI:183-) are identical to official `networks.py` and `OneClass.py`. SDRI only adds `tune_nearest_neighbors` and `evaluate_beta_recall_kNN` after them. SDRI's `compute_alpha_precision` (SDRI:438-498) is OFF:30-86 with four changes: the centre comes from `real_embedding.c`, the three `###TESTING` lines embed X and Y (SDRI:442-444), `n_steps` is an argument, and a `try/except` wraps authenticity (SDRI:489-493).
- **Same network in, same numbers out.** I gave the official pipeline and SDRI's core the same trained net. All six outputs (curves, Deltas, authenticity) were bit-identical, and TU-new on the same embedding matched too (O1). With the same seed and parameters, SDRI's `OneClassLayer` and the official one train to identical weights (O2).
- **SDRI's defaults change the numbers.** SDRI uses a 2 x 200 net, 20 epochs and a first-80%-of-rows split; the official default is 4 x 32, 1000 epochs, all rows. On the same data the two default pipelines agree within 0.04 in dA on MinMax iris, the official input type. On standardised iris and standard Gaussians they differ by 0.52-0.83, because the official 1000-epoch net collapses there (O3).
- **Authenticity:** SDRI matches the official code, bug included (OFF:80 = SDRI:490). It gives the same order-dependent values. The only difference is that SDRI returns `None` where OFF raises `IndexError` (n_synth > n_real). Neither matches the paper.
- **Beta:** SDRI's `delta_beta` is the official beta-coverage, unchanged. SDRI's extra `beta_recall` key (kNN or OC) has no counterpart in the official files I read. Neither is the paper's Eq. 9 beta-recall.
- **Conclusion:** SDRI is the closest of the three to the official *embedded* pipeline. TU-new is the official metric core verbatim, but it leaves embedding to the caller. TU-old matches neither official pass for alpha-precision. On the paper, SDRI is slightly closer than tim_utils (embedded space, c = 1, 80/20 split). It still shares the official departures from the paper on authenticity and beta.

## Part by part

| Aspect | OFF pipeline | SDRI | Same? |
|---|---|---|---|
| Embedding lines | combined.py:50-57: `model(torch.tensor(X).float())` under `no_grad`, then the same for Y | SDRI:442-444 via `embed_data_numpy` (SDRI:573-575): the same forward pass plus `.detach()` | **Yes** (O1 bit-identical) |
| Which net embeds Y | the net trained on real data | the net trained on real data | Yes |
| Centre | `model.c` = `torch.ones(rep_dim)` (main_tabular.py:513, combined.py:115) | `real_embedding.c` = `torch.ones(d)` (SDRI:522, :440) | **Yes** |
| Raw pass, centre mean(X) | also reported (keys without `_OC`, combined.py:116-117) | absent | **No**: SDRI has only the embedded pass |
| rep_dim | = input dim (main_tabular.py:511-512) | = input dim (SDRI:521) | Yes |
| Network size | 4 hidden x 32 (`num_layers=4`, main_tabular.py:103-104) | 2 hidden x 200 (SDRI:503-504) | **No** |
| Epochs, lr, weight decay, warm-up | 1000, 2e-3, 2e-3, 20 | 20, 1e-3, 1e-2, 10 (SDRI:509-512) | **No** |
| Split | `train_prop=1.0`: fit on all real rows | `train_prop=0.8`: fit on the first 80% of rows, no shuffle. Validation loss is computed but never used (same upstream code) | **No** |
| Seed | `torch.manual_seed(1)` at import (networks.py:46); after that, call order decides | `torch.manual_seed(1)` at import (SDRI:26); same behaviour | Same mechanism |
| Global warnings filter | `simplefilter("ignore")` at import (OFF:23-25, networks.py) | same (SDRI:20-22) | Yes |
| `'skip'` | no such option; the official pipeline trains only one net | `embed_synthetic='skip'` is truthy, so SDRI trains a second net on Y and runs OC `beta_recall` (SDRI:529-540). The deltas are unchanged (O4) | SDRI-only |
| Steps | fixed 30 (OFF:35) | `steps` / `n_steps` argument, default 30 | Same at default |
| Beta name and quantity | `beta_coverage_curve`, `Delta_coverage_beta`, saved as `beta_cv`/`Dcb` | same code. Exposed as `beta_coverage` / `delta_beta`; `calculate_alpha_beta.py:57` saves it as "beta" | Same quantity, **renamed** "beta" downstream |
| Extra recall | none | `beta_recall` key: kNN-tuned (SDRI:350) or OC (SDRI:397) | SDRI-only |
| Authenticity | `real_to_real[real_to_synth_args] < real_to_synth` (OFF:80) | identical (SDRI:490), with a bare `except` giving `None` (SDRI:492) | **Yes, bug included** |
| Input data | MinMax-scaled features plus the `target` column (main_tabular.py:128-150) | parquet `.to_numpy()` (calculate_alpha_beta.py:52); scaling not visible | Unknown |
| Model choice on validation loss | no | no | Yes (both deviate from the paper) |

## Experiments

Data: iris, random 75/75 split. "std" means standardised, Y = other half + N(0, 0.1); "minmax" means MinMax-scaled, Y + N(0, 0.03). "Gauss" means 4-d N(0, I), n = 500; good = a fresh draw, collapsed = the inner 30% by norm. Values are dA / dB / auth with 30 steps. SDRI runs use `embed_synthetic='skip'`, as `calculate_alpha_beta.py` does. Seeds are set with `torch.manual_seed` immediately before each fit.

**O1, the same trained net (official params, minmax iris, seed 0).**

| | dA / dB / auth |
|---|---|
| OFF_OC (combined.py OC branch) | 0.9034 / 0.5248 / 0.5733 |
| SDRI `compute_alpha_precision(X, Y, net, 30)` | 0.9034 / 0.5248 / 0.5733 (all 6 outputs `array_equal`) |
| TU-new on phi(X), phi(Y), c = 1 | 0.9034 / 0.5248 / 0.5733 (all 6 equal) |

Authenticity on the same net:

| Synthetic set | OFF | SDRI | paper definition |
|---|---|---|---|
| Y | 0.5733 | 0.5733 | 0.4000 |
| Y reversed | 0.4133 | 0.4133 | 0.4000 |
| Y[:20] | 0.8800 | 0.8800 | 0.4500 |
| 150 synth vs 75 real | `IndexError` | `None` | not computed |

**O2, network code.** With the same seed and parameters, `representations.OneClass.OneClassLayer` and SDRI's `OneClassLayer` trained to identical `state_dict`s. That held for both the official parameters (layers 32x4, 32x32 x3, 4x32) and SDRI's (200x4, 200x200, 4x200). So SDRI's net is the official class with different hyperparameters.

**O3, default pipelines on the same data.** "SDRI 1000 ep" means SDRI's params with epochs = 1000. "SDRI all rows" means SDRI's params with `train_prop=1`. "med" is the median of ||phi(x) - 1|| under the official net.

| Data, seed | OFF_OC | OFF raw | SDRI default | SDRI 1000 ep | SDRI all rows | TU-old |
|---|---|---|---|---|---|---|
| std iris, 0 (med 0.015) | .044/.126/.707 | .896/.472/.453 | .870/.494/.480 | .187/.039/.867 | .900/.398/.600 | .937/.472/.453 |
| std iris, 1 (med 0.020) | .086/.139/.800 | .896/.472/.453 | .905/.394/.587 | .195/.155/.920 | .891/.475/.427 | .937/.472/.453 |
| minmax iris, 0 (med 0.240) | .903/.525/.573 | .889/.502/.507 | .863/.403/.427 | .665/.287/.480 | .869/.412/.453 | .954/.502/.507 |
| minmax iris, 1 (med 0.257) | .930/.451/.560 | .889/.502/.507 | .914/.446/.427 | .740/.298/.587 | .923/.461/.413 | .954/.502/.507 |
| gauss good, 0 (med 0.186) | .411/.265/.674 | .964/.503/.480 | .959/.478/.478 | .529/.309/.584 | .960/.513/.480 | .956/.503/.480 |
| gauss good, 1 (med 0.234) | .431/.254/.622 | .964/.503/.480 | .948/.496/.490 | .533/.295/.616 | .948/.520/.476 | .956/.503/.480 |
| gauss collapsed, 0 | .281/.302/.676 | .320/.444/.590 | .426/.372/.692 | .403/.447/.614 | .423/.374/.722 | .685/.444/.590 |
| gauss collapsed, 1 | .342/.392/.678 | .320/.444/.590 | .365/.401/.692 | .448/.421/.624 | .371/.380/.674 | .685/.444/.590 |

Same Gaussians MinMax-scaled (exp2.py), OFF_OC / OFF raw / SDRI default:
- good, seed 0: .964/.474/.492, .967/.492/.478, .982/.519/.482.
- good, seed 1: .947/.465/.498, same raw, .969/.435/.478.
- collapsed, seed 0: .831/.555/.498, .322/.450/.582, .816/.534/.524.
- collapsed, seed 1: .824/.571/.520, same raw, .848/.574/.478.

What O3 shows:
- On MinMax iris, the official input type, OFF_OC and SDRI agree to within 0.02-0.04 in dA. dB and auth differ by up to 0.12 and 0.15.
- On standardised inputs the official 1000-epoch net collapses toward the centre and dA drops to 0.04-0.43. SDRI's 20-epoch net does not collapse. With 1000 epochs SDRI collapses as well (dA 0.19 on std iris). So the epoch count, not the layer shape, is the main driver of the difference.
- The 80/20 split moves SDRI's numbers by up to about 0.1 (compare "SDRI default" with "SDRI all rows").
- On MinMax Gaussians, both embedded passes score the collapsed generator 0.82-0.85, near the good one at 0.95-0.98. Only OFF raw (centre mean(X)) separates them (0.32). I did not investigate why. On standard Gaussians, SDRI separates good from collapsed (0.95-0.96 vs 0.37-0.43). OFF_OC separates them weakly (0.41-0.43 vs 0.28-0.34) because its net degrades.
- TU-old's dB and auth equal OFF raw's in every row, since neither depends on the centre. Its dA (centre `ones`, raw) matches neither official pass.

**O4, seeding and `'skip'` (minmax iris).**
- Two consecutive SDRI calls after a single `manual_seed(0)` give .863/.403/.427, then .864/.533/.493. Results depend on call order, as in the official code.
- With seed 0, `'skip'` and `False` give identical deltas. Only `beta_recall` differs: OC [.04 .37 .47 .56 .76] vs kNN [.03 .24 .39 .59 .77] at every 6th alpha.

**Not run:** `main_tabular.py` and `combined.py` as imported (TensorFlow, generators, COVID data); `calculate_alpha_beta.py` (needs torchrun env vars and parquet files); the paper's GAN numbers.

## Authenticity and beta-coverage: official or paper?

- **Authenticity: SDRI = official, not the paper.** The expression is character-identical (OFF:80, SDRI:490). The query direction is real-anchored: the synthetic index is queried with real rows. The result is then indexed by synthetic row numbers. The values are the same as the official ones, including the order dependence (0.573 vs 0.413 for Y and Y reversed, O1). The paper's synthetic-anchored test gives 0.400 for both. SDRI's `except` turns the official `IndexError` into `None`. TU-old does the same; TU-new raises like OFF.
- **Beta-coverage: SDRI = official, not the paper.** `delta_beta` is the official `Delta_coverage_beta`, bit-identical in O1. It is coverage with k = 1: only the single nearest synthetic point is tested for ball membership, and the radius comes from the matched points. The paper's Eq. 9 instead takes the nearest synthetic point inside B(c_g, r_beta), with r_beta over all synthetic points and k tuned. The official code at least names it coverage. SDRI's driver saves it as "beta" (calculate_alpha_beta.py:57), which invites reading it as the paper's beta-recall.
- **SDRI's `beta_recall` key** (kNN-tuned or OC) is closer in spirit to the paper's recall, but it comes from neither the official metric files nor the official pipeline, and `calculate_alpha_beta.py` does not save it.

## How each implementation stands relative to the official code

| | vs official code | vs paper |
|---|---|---|
| **SDRI** | Official network class and metric core, plus the official `_OC` pass structure (embed with the real net, c = 1). Bit-identical given the same net (O1, O2). It differs in hyperparameters (2 x 200, 20 epochs, lr 1e-3, wd 1e-2, 80/20 split), lacks the raw pass, and adds `'skip'` / `beta_recall` and a `None` fallback | Embedded space, c = 1 and an 80/20 split match the paper's description; the net size, the lack of validation-based tuning, authenticity and beta do not |
| **TU-new** | The official `compute_alpha_precision`, verbatim apart from the warnings filter and the name. It reproduces OFF_OC exactly if the caller embeds with the official net and passes `model.c` (O1) | Same as OFF: coverage instead of recall, official authenticity bug |
| **TU-old** | Official core and network class, but `compute_metrics` feeds **raw** data with centre `ones`. dA matches neither official pass; dB and auth equal OFF raw (O3). Its net (2 x 200, 100 epochs) feeds only `beta_recall` | Raw space, so further from the paper than SDRI on alpha-precision |

## Conclusion

- **Closest to the official code:** for the metric core, TU-new and SDRI tie, since both are the official function. For the end-to-end pipeline, **SDRI**: it is the only one that embeds with the real net and uses `model.c`, like the official `_OC` pass. To reproduce official numbers exactly, SDRI would need the official hyperparameters (4 x 32, 1000 epochs, lr and wd 2e-3, `train_prop=1`) and MinMax inputs. On standardised data those settings collapse (O3).
- **Closest to the paper:** **SDRI**, narrowly, because of the embedded space, c = 1 and the 80/20 split. But SDRI, the official code and both tim_utils files all share the paper deviations that matter most: real-anchored, buggy authenticity, and coverage in place of beta-recall. None of them computes the paper's authenticity or Eq. 9 beta-recall in `delta_beta` / `authenticity`.
