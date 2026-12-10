import numpy as np
import pandas as pd
import pytest

from tim_utils.copulas import Copula
from tim_utils.kde import KernelDensity
from tim_utils import utils


@pytest.fixture
def data():
    return np.random.default_rng(0).normal(size=(60, 2))


@pytest.mark.parametrize("bandwidth", [0.5, "scott", "silverman", "nigh"])
def test_kde_fit_score(data, bandwidth):
    kde = KernelDensity(bandwidth=bandwidth).fit(data)
    scores = kde.score_samples(data[:5])
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))
    assert kde.bandwidth_ > 0


@pytest.mark.parametrize("kernel", ["gaussian", "tophat", "linear", "epanechnikov", "exponential"])
def test_kde_sample(data, kernel):
    kde = KernelDensity(kernel=kernel, bandwidth=0.5).fit(data)
    s1 = kde.sample(20, random_state=1)
    s2 = kde.sample(20, random_state=1)
    assert s1.shape == (20, 2)
    np.testing.assert_allclose(s1, s2)
    # sampling must not change the fitted bandwidth (it used to become an array)
    assert kde.bandwidth_ == 0.5
    kde.score_samples(data[:3])


def test_kde_sample_weight(data):
    w = np.ones(len(data))
    kde = KernelDensity(bandwidth=0.5).fit(data, sample_weight=w)
    assert kde.sample(5, random_state=0).shape == (5, 2)


@pytest.mark.parametrize("copula_type", ["gaussian", "t", "vine"])
def test_copula_fit_sample(data, copula_type):
    df = pd.DataFrame(data, columns=["a", "b"]).assign(const=1.0)
    cop = Copula(copula_type=copula_type).fit(df)
    out = cop.sample(n_samples=25, random_state=0)
    assert list(out.columns) == ["a", "b", "const"]
    assert out.shape == (25, 3)
    assert (out["const"] == 1.0).all()


def test_utils_helpers():
    assert utils.compress_rle([1, 1, 2, 3, 3, 3]) == "[1]*2 + [2] + [3]*3"
    assert utils.compress_rle([]) == "[]"
    nothing = utils.Nothing()
    assert nothing.foo.bar() is None
    assert nothing.transform(5) == 5
    assert [len(x) for x in utils.gen_(2, [1])] == [1, 1]


def test_find_nclusters_restores_warnings(data):
    import warnings

    original = warnings.warn
    res = utils.find_nClusters(data, max_clusters=3)
    assert res.n in (1, 2, 3)
    assert warnings.warn is original


def test_spec_scaler_roundtrip():
    specs = pd.DataFrame({"name": ["a", "b"], "lower": [0.0, 10.0], "upper": [2.0, 20.0]})
    df = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [10.0, 15.0, 25.0], "c": [1.0, 2.0, 3.0]})
    sc = utils.SpecScaler(specs)
    scaled = sc.transform(df)
    np.testing.assert_allclose(scaled["a"], [0.0, 0.5, 1.0])
    back = sc.inverse_transform(scaled)
    np.testing.assert_allclose(back[["a", "b"]].to_numpy(float), df[["a", "b"]].to_numpy())
    stats = sc.return_stats(df)
    assert int(stats.loc[stats["Parameter"] == "b", "Above"].iloc[0]) == 1
