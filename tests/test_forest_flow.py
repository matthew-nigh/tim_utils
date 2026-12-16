"""Tests for tim_utils.forest_flow (Forest-Flow generator).

Models are tiny (few noise levels, noise draws and trees) so the suite stays
fast; they check the plumbing, not sample quality. Tests that fit a model need
xgboost (``pip install "tim_utils[forest]"``) and are skipped without it.
"""
import importlib.util
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tim_utils.forest_flow import ForestFlow

needs_xgb = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None,
                               reason="xgboost not installed (tim_utils[forest] extra)")
TINY = dict(n_t=4, n_noise=3, n_estimators=5, max_depth=3, n_jobs=1)


@pytest.fixture
def mixed():
    rng = np.random.default_rng(0)
    n = 48
    x = rng.normal(size=n)
    return pd.DataFrame({
        "x": x,
        "count": rng.integers(0, 6, n),
        "flag": rng.integers(0, 2, n).astype(bool),
        "colour": pd.Categorical(rng.choice(["red", "green", "blue"], n)),
        "kind": rng.choice(["a", "b", "c", "d"], n),  # object / str dtype
        "label": np.where(x + rng.normal(scale=0.5, size=n) > 0, "pos", "neg"),
    })


def _check_like(out, df, n):
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) == n
    assert out.dtypes.to_dict() == df.dtypes.to_dict()
    assert not out.isna().any().any()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype) or df[c].dtype == object \
                or pd.api.types.is_string_dtype(df[c].dtype):
            assert set(out[c]) <= set(df[c].dropna())
        elif pd.api.types.is_numeric_dtype(df[c].dtype) and not pd.api.types.is_bool_dtype(df[c].dtype):
            assert out[c].min() >= df[c].min() and out[c].max() <= df[c].max()


def test_import_does_not_load_xgboost():
    code = ("import sys, tim_utils, tim_utils.forest_flow, tim_utils.utils; "
            "from tim_utils import *; tim_utils.utils.ForestFlow(); "
            "print('xgboost' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_clear_error_without_xgboost(monkeypatch, mixed):
    monkeypatch.setitem(sys.modules, "xgboost", None)  # makes `import xgboost` fail
    with pytest.raises(ImportError, match=r"tim_utils\[forest\]"):
        ForestFlow(**TINY).fit(mixed)


def test_exposed_in_namespace():
    import tim_utils

    ns = {}
    exec("from tim_utils import *", ns)
    assert ns["forest_flow"].ForestFlow is ForestFlow
    assert tim_utils.tim.ForestFlow is ForestFlow


@needs_xgb
def test_dataframe_round_trip(mixed):
    df = mixed.drop(columns="label")
    before = df.copy()
    ff = ForestFlow(random_state=0, **TINY).fit(df)
    out = ff.sample(30)
    _check_like(out, df, 30)
    assert isinstance(out.index, pd.RangeIndex)
    assert ff.multi_output_ and ff.classes_ is None
    pd.testing.assert_frame_equal(df, before)  # input untouched
    assert len(ff.sample()) == len(df)  # default: as many rows as the training data
    assert ff.sample(0).shape == (0, df.shape[1])


@needs_xgb
def test_categorical_with_int_and_binary_numpy_readonly():
    """The combination that breaks the public packages on pandas 3 (read-only array)."""
    rng = np.random.default_rng(1)
    n = 40
    X = np.c_[rng.normal(size=n), rng.integers(0, 5, n), rng.integers(0, 2, n),
              rng.integers(0, 3, n)].astype(float)
    X.flags.writeable = False
    ff = ForestFlow(cat_cols=[3], int_cols=[1], bin_cols=[2], random_state=0, **TINY).fit(X)
    out = ff.sample(25)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64 and out.shape == (25, 4)
    for k in (1, 2, 3):
        np.testing.assert_array_equal(out[:, k], np.round(out[:, k]))
        assert set(np.unique(out[:, k])) <= set(np.unique(X[:, k]))
    assert out[:, 0].min() >= X[:, 0].min() and out[:, 0].max() <= X[:, 0].max()


@needs_xgb
def test_label_column(mixed):
    ff = ForestFlow(random_state=0, **TINY).fit(mixed, y="label")
    assert list(ff.classes_) == ["neg", "pos"]
    np.testing.assert_allclose(ff.class_prior_, mixed["label"].value_counts(normalize=True).sort_index())
    assert len(ff.models_) == 2 and len(ff.models_[0]) == TINY["n_t"] - 1
    out = ff.sample(40)
    _check_like(out, mixed, 40)  # label column back in its original place

    cond = ff.sample(y=["pos"] * 5 + ["neg"] * 3)
    assert list(cond["label"]) == ["pos"] * 5 + ["neg"] * 3


@needs_xgb
def test_separate_labels(mixed):
    X, y = mixed.drop(columns="label"), mixed["label"].rename("target")
    Xs, ys = ForestFlow(random_state=0, **TINY).fit(X, y).sample(20)
    _check_like(Xs, X, 20)
    assert isinstance(ys, pd.Series) and ys.name == "target" and set(ys) <= {"neg", "pos"}

    Xa, ya = ForestFlow(random_state=0, **TINY).fit(X.to_numpy(), y.to_numpy()).sample(20)
    assert isinstance(Xa, np.ndarray) and isinstance(ya, np.ndarray) and len(ya) == 20


@needs_xgb
def test_missing_values(mixed):
    df = mixed.drop(columns="label")
    df["count"] = df["count"].astype("Int64")
    df["flag"] = df["flag"].astype("boolean")
    df.loc[::4, "x"] = np.nan
    df.loc[1::5, "count"] = pd.NA
    df.loc[2::6, "colour"] = np.nan
    df.loc[3::7, "kind"] = None
    df.loc[6::9, "flag"] = pd.NA
    df.loc[5, :] = pd.NA  # an all-missing row is dropped
    ff = ForestFlow(random_state=0, **TINY).fit(df, y=mixed["label"])
    assert not ff.multi_output_  # one model per column with missing data
    assert ff.n_train_ == len(df) - 1
    assert isinstance(ff.models_[0][0], list) and len(ff.models_[0][0]) == len(ff._enc_lo)
    out, y = ff.sample(30)
    _check_like(out, df, 30)
    assert out["count"].dtype == "Int64"


@needs_xgb
def test_explicit_int_cols_for_float_column(mixed):
    df = mixed[["x", "count"]].astype(float)
    df.loc[::5, "count"] = np.nan
    out = ForestFlow(int_cols=["count"], random_state=0, **TINY).fit(df).sample(20)
    np.testing.assert_array_equal(out["count"], np.round(out["count"]))


@needs_xgb
def test_reproducible(mixed):
    a = ForestFlow(random_state=3, **TINY).fit(mixed, y="label")
    b = ForestFlow(random_state=3, **TINY).fit(mixed, y="label")
    pd.testing.assert_frame_equal(a.sample(20), b.sample(20))  # default sampling stream
    pd.testing.assert_frame_equal(a.sample(20, random_state=7), b.sample(20, random_state=7))
    pd.testing.assert_frame_equal(a.sample(20, random_state=7), a.sample(20, random_state=7))
    assert not a.sample(20, random_state=7).equals(a.sample(20, random_state=8))

    # Independent of how the models are distributed over workers.
    params = {**TINY, "n_jobs": 2}
    c = ForestFlow(random_state=3, **params).fit(mixed, y="label")
    pd.testing.assert_frame_equal(a.sample(20, random_state=1), c.sample(20, random_state=1))


@needs_xgb
def test_learns_simple_distribution():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(80, 1))
    X = np.c_[2 * z + 5, -z + rng.normal(scale=0.3, size=(80, 1))]
    out = ForestFlow(n_t=10, n_noise=20, n_estimators=30, n_jobs=1, random_state=0).fit(X).sample(400)
    np.testing.assert_allclose(out.mean(0), X.mean(0), atol=0.4)
    np.testing.assert_allclose(out.std(0), X.std(0), rtol=0.35)
    assert np.corrcoef(out.T)[0, 1] < -0.6


@needs_xgb
def test_errors(mixed):
    with pytest.raises(ValueError, match="missing"):
        ForestFlow(**TINY).fit(mixed.drop(columns="label"), y=[None] + ["a"] * (len(mixed) - 1))
    ff = ForestFlow(**TINY).fit(mixed[["x", "count"]])
    with pytest.raises(ValueError, match="labels"):
        ff.sample(y=["a"])
    with pytest.raises(TypeError, match="cat_cols"):
        ForestFlow(cat_cols=["colour"], **TINY).fit(mixed[["x", "kind", "colour"]])
    with pytest.raises(ValueError, match="both"):
        ForestFlow(cat_cols=["count"], int_cols=["count"], **TINY).fit(mixed)
    with pytest.raises(ValueError, match="n_t"):
        ForestFlow(n_t=1).fit(mixed)
    labelled = ForestFlow(**TINY).fit(mixed, y="label")
    with pytest.raises(ValueError, match="Unknown labels"):
        labelled.sample(y=["maybe"])


def test_sklearn_params():
    from sklearn.base import clone

    ff = ForestFlow(n_t=10, cat_cols=["a"], random_state=1)
    c = clone(ff)
    assert c.get_params() == ff.get_params()
    assert c.set_params(n_noise=7).n_noise == 7
