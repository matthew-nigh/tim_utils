"""Tests for tim_utils.syn_data.score_alpha_beta (score-based alpha-precision / beta-recall)."""
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import LedoitWolf

from tim_utils.syn_data import score_alpha_beta as sab
from tim_utils.syn_data.score_alpha_beta import (
    alpha_precision,
    beta_recall,
    compute_score_alpha_beta,
    integrated_delta,
    score_support,
)

ESTS = ["mahalanobis", "gmm", "kde"]


# --------------------------------------------------------------------------- data helpers


def corr_gauss(n, d=4, rho=0.8, seed=0, scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    S = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    return scale * rng.normal(size=(n, d)) @ np.linalg.cholesky(S).T + shift


def bimodal(n, seed=0, modes=(-2.0, 2.0)):
    rng = np.random.default_rng(seed)
    return (rng.choice(modes, n) + rng.normal(size=n))[:, None]


# Copy of the Dec 28 review's benchmark generator (alpha-review-dec28/scripts/exp.py,
# make() and variants()), restricted to the data sets used below, so these tests can
# check agreement with the follow-up's stored SHRINK-LW-LOO / GMM-BIC / KDE-scott numbers.
def _variants(gen, X, m, sd, rng):
    F32 = lambda A: np.asarray(A, np.float32)  # noqa: E731
    n, d = X.shape
    out = {"good": gen(n), "narrow": m + 0.5 * (gen(n) - m), "wide": m + 2.0 * (gen(n) - m)}
    sh = np.zeros(d)
    sh[0] = 1.0
    out["shift1sd"] = gen(n) + sh * sd
    O = gen(n)
    k = n // 5
    u = rng.normal(size=(k, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    O[:k] = m + 5.0 * sd * u
    out["outliers20"] = O
    C10 = gen(10)
    out["collapsed10"] = np.repeat(C10, int(np.ceil(n / 10)), 0)[:n] + rng.normal(0, 0.05, (n, d)) * sd
    out["memorized"] = X + rng.normal(0, 0.01, X.shape) * sd
    if d > 1:
        D = gen(n)
        out["decorrelated"] = np.stack([rng.permutation(D[:, j]) for j in range(d)], 1)
    return {key: F32(v) for key, v in out.items()}


def _bench(name, seed):
    F32 = lambda A: np.asarray(A, np.float32)  # noqa: E731
    rng = np.random.default_rng(1000 + seed)
    if name == "g4_corr":
        L = np.linalg.cholesky(0.8 * np.ones((4, 4)) + 0.2 * np.eye(4))
        gen = lambda n: rng.normal(size=(n, 4)) @ L.T  # noqa: E731
        X = F32(gen(500))
        return X, _variants(gen, X, np.zeros(4), np.ones(4), rng)
    if name == "bimodal":
        def gen(n):
            s = rng.choice([-2.0, 2.0], n)
            return (s + rng.normal(size=n))[:, None]
        X = F32(gen(500))
        syn = _variants(gen, X, np.zeros(1), np.array([np.sqrt(5.0)]), rng)
        syn["gap"] = F32(rng.normal(0, np.sqrt(5.0), (500, 1)))
        syn["onemode"] = F32(rng.normal(2, 1, (500, 1)))
        return X, syn
    if name == "wine":
        from sklearn.datasets import load_wine
        A = load_wine().data.astype(np.float64)
        perm = rng.permutation(len(A))
        h = len(A) // 2
        X, H = A[perm[:h]], A[perm[h:2 * h]]
        m, sd = X.mean(0), X.std(0)

        def gen(n):
            idx = rng.permutation(len(H))[:n] if n <= len(H) else rng.integers(0, len(H), n)
            return H[idx] + rng.normal(0, 0.1, (len(idx), A.shape[1])) * sd
        syn = _variants(gen, X, m, sd, rng)
        return F32(X), syn
    raise ValueError(name)


# Seed-0 dA values stored by the follow-up (alpha-review-dec28/followup/results/all_raw.csv).
FOLLOWUP_SEED0 = {
    ("g4_corr", "mahalanobis"): {
        "good": 0.9588775268, "narrow": 0.1870344828, "wide": 0.2011034483,
        "shift1sd": 0.4724137931, "outliers20": 0.8291557669, "collapsed10": 0.7651700357,
        "memorized": 0.9913388823, "decorrelated": 0.2917241379},
    ("wine", "mahalanobis"): {
        "good": 0.821774506, "narrow": 0.069352964, "wide": 0.0337078652,
        "shift1sd": 0.6179775281, "outliers20": 0.6683456025, "collapsed10": 0.8897780865,
        "memorized": 0.8465710965, "decorrelated": 0.2429290972},
    ("bimodal", "gmm"): {
        "good": 0.9588394768, "narrow": 0.6491795482, "wide": 0.3868965517,
        "shift1sd": 0.3383448276, "outliers20": 0.7777931034, "collapsed10": 0.866216409,
        "memorized": 0.990568371, "gap": 0.7204137931, "onemode": 0.9343495838},
    ("bimodal", "kde"): {
        "good": 0.963843044, "narrow": 0.6785065398, "wide": 0.3933793103,
        "shift1sd": 0.356137931, "outliers20": 0.7938549346, "collapsed10": 0.8561997622,
        "memorized": 0.964489893, "gap": 0.744960761, "onemode": 0.9812841855},
}


# --------------------------------------------------------------------------- behavior


@pytest.mark.parametrize("est", ESTS)
def test_good_sample_scores_high(est):
    X, Y = corr_gauss(600, seed=0), corr_gauss(600, seed=1)
    r = compute_score_alpha_beta(X, Y, est)
    assert r.Delta_precision_alpha > 0.85
    assert r.Delta_recall_beta > 0.85


@pytest.mark.parametrize("est", ESTS)
def test_narrow_sample_loses_beta_recall(est):
    X = corr_gauss(600, seed=0)
    good = compute_score_alpha_beta(X, corr_gauss(600, seed=1), est)
    narrow = compute_score_alpha_beta(X, corr_gauss(600, seed=2, scale=0.5), est)
    assert narrow.Delta_recall_beta < good.Delta_recall_beta - 0.4
    # real points fall outside the narrow synthetic support: curve below the diagonal
    assert np.mean(narrow.beta_recall_curve - narrow.alphas) < -0.2


@pytest.mark.parametrize("est", ESTS)
def test_mode_dropping_loses_beta_recall_not_alpha(est):
    X = bimodal(600, seed=0)
    onemode = np.random.default_rng(5).normal(2.0, 1.0, (600, 1))
    good = compute_score_alpha_beta(X, bimodal(600, seed=1), est)
    drop = compute_score_alpha_beta(X, onemode, est)
    # half the real points are uncovered: R(beta) ~ beta / 2, so Delta ~ 0.5
    assert drop.Delta_recall_beta < 0.65
    assert drop.Delta_recall_beta < good.Delta_recall_beta - 0.3
    assert drop.Delta_precision_alpha > 0.8


@pytest.mark.parametrize("est", ESTS)
@pytest.mark.parametrize("kind", ["shift", "wide"])
def test_shifted_or_wide_sample_loses_alpha(est, kind):
    X = corr_gauss(600, seed=0)
    Y = corr_gauss(600, seed=3, shift=np.array([1.5, 0, 0, 0])) if kind == "shift" \
        else corr_gauss(600, seed=3, scale=2.0)
    good = compute_score_alpha_beta(X, corr_gauss(600, seed=1), est)
    bad = compute_score_alpha_beta(X, Y, est)
    assert bad.Delta_precision_alpha < good.Delta_precision_alpha - 0.3


def test_decorrelated_sample_detected_by_default():
    X = corr_gauss(600, seed=0)
    rng = np.random.default_rng(9)
    D = corr_gauss(600, seed=4)
    Y = np.stack([rng.permutation(D[:, j]) for j in range(D.shape[1])], 1)
    r = compute_score_alpha_beta(X, Y)
    assert r.Delta_precision_alpha < 0.6
    # the rounder synthetic support still covers most real points: recall stays high
    assert r.Delta_recall_beta > r.Delta_precision_alpha + 0.2


def test_fully_collapsed_synthetic_has_zero_beta_recall():
    X = corr_gauss(300, seed=0)
    Y = np.repeat(X[:1], 50, axis=0)  # one point repeated: constant in every column
    r = compute_score_alpha_beta(X, Y)
    assert np.all(r.beta_recall_curve <= 1.0 / len(X))
    assert r.Delta_recall_beta < 0.05
    assert r.info["beta"]["n_features_used"] == 0
    assert np.isfinite(r.Delta_precision_alpha)


# --------------------------------------------------------------------------- invariances


@pytest.mark.parametrize("est", ESTS)
def test_row_order_invariance(est):
    X, Y = bimodal(300, seed=0), bimodal(250, seed=1, modes=(-2.0, 2.5))
    if est != "gmm":
        X, Y = corr_gauss(300, seed=0), corr_gauss(250, seed=1, scale=0.8)
    r1 = compute_score_alpha_beta(X, Y, est, beta_coverage=True)
    p, q = np.random.default_rng(1).permutation(len(X)), np.random.default_rng(2).permutation(len(Y))
    r2 = compute_score_alpha_beta(X[p], Y[q], est, beta_coverage=True)
    np.testing.assert_allclose(r1.alpha_precision_curve, r2.alpha_precision_curve, atol=1e-12)
    np.testing.assert_allclose(r1.beta_recall_curve, r2.beta_recall_curve, atol=1e-12)
    np.testing.assert_allclose(r1.beta_coverage_curve, r2.beta_coverage_curve, atol=1e-12)
    np.testing.assert_allclose(r1.real_scores_real_model[p], r2.real_scores_real_model, rtol=1e-8)


@pytest.mark.parametrize("est", ESTS)
def test_symmetry_alpha_equals_swapped_beta(est):
    X = corr_gauss(200, d=3, seed=0)
    Y = corr_gauss(150, d=3, seed=1, scale=0.7, shift=0.3)
    xy, yx = compute_score_alpha_beta(X, Y, est), compute_score_alpha_beta(Y, X, est)
    np.testing.assert_array_equal(xy.alpha_precision_curve, yx.beta_recall_curve)
    np.testing.assert_array_equal(xy.beta_recall_curve, yx.alpha_precision_curve)
    assert xy.Delta_precision_alpha == yx.Delta_recall_beta
    np.testing.assert_array_equal(
        alpha_precision(X, Y, est)[1], beta_recall(real=Y, synthetic=X, estimator=est)[1])


def test_affine_invariance_of_feature_scaling():
    X, Y = corr_gauss(200, seed=0), corr_gauss(200, seed=1, scale=0.8)
    a, b = np.array([1.0, 1e3, 1e-3, 5.0]), np.array([0.0, -7.0, 1e5, 2.0])
    for est in ESTS:
        r1 = compute_score_alpha_beta(X, Y, est)
        r2 = compute_score_alpha_beta(X * a + b, Y * a + b, est)
        np.testing.assert_allclose(r1.alpha_precision_curve, r2.alpha_precision_curve, atol=1e-12)
        np.testing.assert_allclose(r1.beta_recall_curve, r2.beta_recall_curve, atol=1e-12)


# --------------------------------------------------------------------------- agreement with the follow-up


@pytest.mark.parametrize("key", list(FOLLOWUP_SEED0))
def test_matches_followup_numbers(key):
    data, est = key
    X, syn = _bench(data, 0)
    for variant, expected in FOLLOWUP_SEED0[key].items():
        got = alpha_precision(X, syn[variant], est, random_state=0)[2]
        assert got == pytest.approx(expected, abs=1e-6), (data, est, variant)


def test_multimodal_options_fix_bimodal_narrow_and_shift():
    # Follow-up: on the bimodal toy RAW-mean / Mahalanobis over-penalizes narrow (gap ~.61
    # against oracle ~.22) and under-penalizes shift (~.26 against ~.56); GMM/KDE fix both.
    gaps = {}
    for est in ESTS:
        X, syn = _bench("bimodal", 0)
        dA = {k: alpha_precision(X, syn[k], est)[2] for k in ("good", "narrow", "shift1sd")}
        gaps[est] = (dA["good"] - dA["narrow"], dA["good"] - dA["shift1sd"])
    for est in ("gmm", "kde"):
        assert gaps[est][0] < gaps["mahalanobis"][0] - 0.2
        assert gaps[est][1] > gaps["mahalanobis"][1] + 0.2
    r = compute_score_alpha_beta(X, syn["good"], "gmm")
    assert r.info["alpha"]["n_components"] == 2


# --------------------------------------------------------------------------- internals


@pytest.mark.parametrize("n,d", [(5, 1), (7, 3), (40, 6), (25, 30)])
def test_vectorized_loo_matches_sklearn_refits(n, d):
    rng = np.random.default_rng(n * d)
    Z = rng.normal(size=(n, d)) @ rng.normal(size=(d, d))
    Z = (Z - Z.mean(0)) / Z.std(0)
    fast = sab._lw_mahalanobis_loo(Z)
    slow = []
    for i in range(n):
        m = LedoitWolf().fit(np.delete(Z, i, 0))
        v = Z[i] - m.location_
        slow.append(np.sqrt(v @ np.linalg.solve(m.covariance_, v)))
    np.testing.assert_allclose(fast, slow, rtol=1e-9)


def test_kde_support_scores_are_leave_one_out():
    X = corr_gauss(50, d=2, seed=0)
    s = score_support(X, X, "kde")
    # in-sample density of a point is higher than its leave-one-out density
    assert np.all(s.support_scores > s.query_scores)


def test_gmm_deterministic_given_seed():
    X, Y = bimodal(300, seed=0), bimodal(300, seed=1)
    r1 = compute_score_alpha_beta(X, Y, "gmm", random_state=3)
    r2 = compute_score_alpha_beta(X, Y, "gmm", random_state=3)
    np.testing.assert_array_equal(r1.real_scores_real_model, r2.real_scores_real_model)
    assert r1.Delta_recall_beta == r2.Delta_recall_beta


def test_kde_warns_in_high_dimension():
    X, Y = corr_gauss(100, d=8, seed=0), corr_gauss(100, d=8, seed=1)
    with pytest.warns(UserWarning, match="KDE"):
        compute_score_alpha_beta(X, Y, "kde")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_score_alpha_beta(X[:, :4], Y[:, :4], "kde")


# --------------------------------------------------------------------------- API, inputs, edge cases


def test_result_fields_and_shapes():
    X, Y = corr_gauss(120, seed=0), corr_gauss(80, seed=1)
    r = compute_score_alpha_beta(X, Y, n_steps=11, beta_coverage=True)
    np.testing.assert_allclose(r.alphas, np.linspace(0, 1, 11))
    for curve in (r.alpha_precision_curve, r.beta_recall_curve, r.beta_coverage_curve):
        assert curve.shape == (11,)
        assert np.all((curve >= 0) & (curve <= 1))
        assert np.all(np.diff(curve) >= 0)
    assert r.real_scores_real_model.shape == (120,)
    assert r.synthetic_scores_real_model.shape == (80,)
    assert r.synthetic_scores_synthetic_model.shape == (80,)
    assert r.real_scores_synthetic_model.shape == (120,)
    assert r.Delta_precision_alpha == pytest.approx(integrated_delta(r.alphas, r.alpha_precision_curve))
    assert 0 <= r.info["alpha"]["shrinkage"] <= 1
    assert set(r.to_dict()) >= {"alphas", "Delta_precision_alpha", "Delta_recall_beta", "Delta_coverage_beta"}
    r2 = compute_score_alpha_beta(X, Y, n_steps=11)
    assert r2.beta_coverage_curve is None and r2.Delta_coverage_beta is None
    assert r2.Delta_recall_beta == r.Delta_recall_beta


def test_integrated_delta_extremes():
    a = np.linspace(0, 1, 30)
    assert integrated_delta(a, a) == 1.0
    assert integrated_delta(a, np.zeros(30)) < 0.05


def test_dataframes_accepted_and_aligned_by_name():
    X, Y = corr_gauss(100, seed=0), corr_gauss(90, seed=1)
    cols = ["a", "b", "c", "d"]
    dX, dY = pd.DataFrame(X, columns=cols), pd.DataFrame(Y, columns=cols)
    r_np = compute_score_alpha_beta(X, Y)
    r_df = compute_score_alpha_beta(dX, dY[cols[::-1]])
    np.testing.assert_allclose(r_np.alpha_precision_curve, r_df.alpha_precision_curve)
    np.testing.assert_allclose(r_np.beta_recall_curve, r_df.beta_recall_curve)
    with pytest.raises(ValueError, match="column names"):
        compute_score_alpha_beta(dX, dY.rename(columns={"a": "z"}))
    with pytest.raises(ValueError, match="numeric"):
        compute_score_alpha_beta(dX.assign(a="x"), dY)


@pytest.mark.parametrize("bad, match", [
    (lambda X: X[:, :3], "columns"),
    (lambda X: X[:, 0], "2-D"),
    (lambda X: X[:2], "at least 3 rows"),
    (lambda X: np.where(np.arange(X.shape[1]) == 0, np.nan, X), "NaN"),
])
def test_input_validation(bad, match):
    X = corr_gauss(50, seed=0)
    with pytest.raises(ValueError, match=match):
        compute_score_alpha_beta(X, bad(corr_gauss(50, seed=1)))


def test_bad_options():
    X, Y = corr_gauss(30, seed=0), corr_gauss(30, seed=1)
    with pytest.raises(ValueError, match="estimator"):
        compute_score_alpha_beta(X, Y, "knn")
    with pytest.raises(ValueError, match="constant_columns"):
        compute_score_alpha_beta(X, Y, constant_columns="drop")
    with pytest.raises(ValueError, match="n_steps"):
        compute_score_alpha_beta(X, Y, n_steps=1)


@pytest.mark.parametrize("est", ESTS)
def test_constant_columns(est):
    X = np.column_stack([corr_gauss(200, d=2, seed=0), np.full(200, 3.0)])
    Ym = np.column_stack([corr_gauss(200, d=2, seed=1), np.full(200, 3.0)])
    Yd = np.column_stack([corr_gauss(200, d=2, seed=1), np.full(200, 3.5)])
    ref = compute_score_alpha_beta(X[:, :2], Ym[:, :2], est)
    match = compute_score_alpha_beta(X, Ym, est)
    # matching constant: same as dropping the column
    np.testing.assert_allclose(match.alpha_precision_curve, ref.alpha_precision_curve)
    np.testing.assert_allclose(match.beta_recall_curve, ref.beta_recall_curve)
    assert match.info["alpha"]["constant_columns"] == [2]
    # different constant: outside each other's support (strict), ignored with "ignore"
    diff = compute_score_alpha_beta(X, Yd, est)
    assert np.all(diff.alpha_precision_curve == 0) and np.all(diff.beta_recall_curve == 0)
    assert np.all(np.isinf(diff.synthetic_scores_real_model))
    ign = compute_score_alpha_beta(X, Yd, est, constant_columns="ignore")
    np.testing.assert_allclose(ign.alpha_precision_curve, ref.alpha_precision_curve)
    # a column constant only in the synthetic data: real rows off that value are outside
    Yc = Ym.copy()
    Xv = X.copy()
    Xv[:, 2] = np.random.default_rng(0).normal(3.0, 1.0, 200)
    r = compute_score_alpha_beta(Xv, Yc, est)
    assert r.info["beta"]["constant_columns"] == [2]
    assert r.Delta_recall_beta < 0.05


def test_module_does_not_import_torch():
    code = ("import sys; import tim_utils.syn_data.score_alpha_beta as m; "
            "assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True)
