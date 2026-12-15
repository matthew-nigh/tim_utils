"""Correctness tests for ``tim_utils.kde.KernelDensity``.

Covers the fixes for the 2026-12-08 review (docs/reviews/2026-12-08-opus-review.md):
``nigh_bandwidth`` moved out (C1), float64 storage (H1) and per-dimension
(array) bandwidths in ``score_samples`` (H2).
"""
import numpy as np
import pytest
from sklearn.neighbors import KernelDensity as SKLearnKernelDensity

from tim_utils.kde import NIGH_BANDWIDTH_REPO, KernelDensity

KERNELS = ["gaussian", "tophat", "linear", "epanechnikov", "exponential"]


@pytest.fixture
def data():
    return np.random.default_rng(0).normal(size=(60, 2))


# --- nigh_bandwidth moved -----------------------------------------------------

@pytest.mark.parametrize("fitted", [False, True])
def test_nigh_bandwidth_raises_moved_message(data, fitted):
    kde = KernelDensity(kernel="epanechnikov", bandwidth="nigh")
    if fitted:
        kde.fit(data)
    for args, kwargs in [((), {}), ((0.5,), {}), ((), {"start_bandwidth": 3.0, "bandwidth_step": 1,
                                                      "hold_out_threshold": 0.01})]:
        with pytest.raises(NotImplementedError, match="nigh-bandwidth") as exc:
            kde.nigh_bandwidth(*args, **kwargs)
        assert NIGH_BANDWIDTH_REPO in str(exc.value)
        assert "moved" in str(exc.value)
    if fitted:  # the failed call leaves the fitted model untouched
        assert kde.tree_.data.shape == data.shape


def test_nigh_bandwidth_rule_still_available(data):
    kde = KernelDensity(kernel="epanechnikov", bandwidth="nigh").fit(data)
    assert np.isscalar(kde.bandwidth_) and kde.bandwidth_ > 0
    assert np.all(np.isfinite(kde.score_samples(data)))


def test_fit_does_not_treat_string_y_as_refit_flag(data):
    # ``y="omit_refit"`` used to skip setting ``bandwidth_``; the flag is gone.
    kde = KernelDensity(bandwidth=0.5).fit(data, "omit_refit")
    assert kde.bandwidth_ == 0.5
    assert kde.fitted_data is not None


# --- float64 storage ------------------------------------------------------------

@pytest.mark.parametrize("offset, spread", [(1e6, 1.0), (1.7e9, 86400.0)])
def test_float64_storage_large_offset(offset, spread):
    rng = np.random.default_rng(1)
    X = offset + spread * rng.uniform(size=(200, 1))
    kde = KernelDensity(bandwidth=spread / 50).fit(X)

    assert kde.fitted_data.dtype == np.float64
    np.testing.assert_array_equal(kde.fitted_data, X)
    np.testing.assert_array_equal(np.asarray(kde.tree_.data), X)
    assert len(np.unique(kde.fitted_data)) == 200  # float32 kept only ~61 near 1e6

    # scoring uses the float64 data: identical to scikit-learn
    q = X[:20] + spread / 100
    np.testing.assert_array_equal(
        kde.score_samples(q),
        SKLearnKernelDensity(bandwidth=spread / 50).fit(X).score_samples(q),
    )


def test_float64_sampling_large_offset():
    # Unix timestamps: float32 rounding moved them by up to 64 s.
    rng = np.random.default_rng(2)
    X = 1.7e9 + rng.uniform(0, 86400, size=(500, 1))
    h = 1e-3
    kde = KernelDensity(kernel="tophat", bandwidth=h).fit(X)
    s = kde.sample(1000, random_state=0)
    dist_to_data = np.abs(s - X.T).min(axis=1)
    assert dist_to_data.max() <= h * (1 + 1e-6)


def test_float64_sample_weight(data):
    kde = KernelDensity(bandwidth=0.5).fit(data, sample_weight=np.ones(len(data)))
    assert np.asarray(kde.tree_.sample_weight).dtype == np.float64


# --- per-dimension (array) bandwidth ---------------------------------------------

@pytest.mark.parametrize("kernel", KERNELS)
def test_array_bandwidth_equal_values_match_scalar(data, kernel):
    iso = KernelDensity(kernel=kernel, bandwidth=0.7).fit(data)
    aniso = KernelDensity(kernel=kernel, bandwidth=[0.7, 0.7]).fit(data)
    q = data + 0.1
    np.testing.assert_allclose(aniso.score_samples(q), iso.score_samples(q), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kernel", KERNELS)
def test_array_bandwidth_change_of_scale(data, kernel):
    # Stretching feature 1 by c and its bandwidth by c lowers log-density by log(c).
    c = 250.0
    iso = KernelDensity(kernel=kernel, bandwidth=0.6).fit(data)
    aniso = KernelDensity(kernel=kernel, bandwidth=[0.6, 0.6 * c]).fit(data * [1, c])
    q = data[:15] + 0.05
    np.testing.assert_allclose(
        aniso.score_samples(q * [1, c]), iso.score_samples(q) - np.log(c), rtol=1e-10, atol=1e-9
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_array_bandwidth_score_matches_sample(kernel):
    """Cell probabilities from exp(score_samples) agree with sample() frequencies."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 2)) * [1.0, 3.0]
    w = np.array([1.0, 2.0, 0.5, 1.5])
    h = np.array([0.2, 1.5])
    kde = KernelDensity(kernel=kernel, bandwidth=h).fit(X, sample_weight=w)

    s = kde.sample(40_000, random_state=4)
    assert s.shape == (40_000, 2)
    np.testing.assert_array_equal(kde.bandwidth_, h)  # sampling does not mutate it

    reach = 16 if kernel == "exponential" else 6  # in units of h
    g1 = np.linspace(X[:, 0].min() - reach * h[0], X[:, 0].max() + reach * h[0], 801)
    g2 = np.linspace(X[:, 1].min() - reach * h[1], X[:, 1].max() + reach * h[1], 801)
    G1, G2 = np.meshgrid(g1, g2, indexing="ij")
    dens = np.exp(kde.score_samples(np.column_stack([G1.ravel(), G2.ravel()]))).reshape(G1.shape)
    cell = (g1[1] - g1[0]) * (g2[1] - g2[0])
    assert dens.sum() * cell == pytest.approx(1.0, abs=5e-3)

    # 4 x 4 partition at sample quantiles; compare probability per cell
    e1 = np.quantile(s[:, 0], [0.25, 0.5, 0.75])
    e2 = np.quantile(s[:, 1], [0.25, 0.5, 0.75])
    b1, b2 = np.digitize(g1, e1), np.digitize(g2, e2)
    sb1, sb2 = np.digitize(s[:, 0], e1), np.digitize(s[:, 1], e2)
    for i in range(4):
        for j in range(4):
            p_score = dens[np.ix_(b1 == i, b2 == j)].sum() * cell
            p_sample = np.mean((sb1 == i) & (sb2 == j))
            assert p_score == pytest.approx(p_sample, abs=0.01), (i, j)


def test_array_bandwidth_score_and_refit(data):
    kde = KernelDensity(kernel="epanechnikov", bandwidth=np.array([0.5, 2.0])).fit(data)
    assert np.all(np.isfinite(kde.score_samples(data)))
    assert np.isfinite(kde.score(data))
    np.testing.assert_array_equal(kde.fitted_data, data)  # original scale kept
    # refitting with a scalar bandwidth drops the per-dimension scaling
    kde.set_params(bandwidth=0.5).fit(data)
    np.testing.assert_array_equal(
        kde.score_samples(data),
        SKLearnKernelDensity(kernel="epanechnikov", bandwidth=0.5).fit(data).score_samples(data),
    )


@pytest.mark.parametrize(
    "bandwidth, match",
    [
        ([0.5], "shape"),
        ([0.5, 0.5, 0.5], "shape"),
        ([[0.5, 0.5]], "shape"),
        ([0.5, 0.0], "> 0"),
        ([0.5, -1.0], "> 0"),
        ([0.5, np.nan], "> 0"),
        ([0.5, np.inf], "> 0"),
        (["a", "b"], "positive number"),
    ],
)
def test_array_bandwidth_validation(data, bandwidth, match):
    with pytest.raises(ValueError, match=match):
        KernelDensity(bandwidth=bandwidth).fit(data)


def test_zero_dim_array_bandwidth_is_scalar(data):
    kde = KernelDensity(bandwidth=np.array(0.5)).fit(data)
    assert kde.bandwidth_ == 0.5
    np.testing.assert_array_equal(
        kde.score_samples(data), SKLearnKernelDensity(bandwidth=0.5).fit(data).score_samples(data)
    )
