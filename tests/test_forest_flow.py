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


# ------------------------------------------------------- memorization check
# The check itself lives in tim_utils.syn_data (tests/test_syn_data_memorization.py);
# these tests cover the ForestFlow.memorization_check wrapper.
from tim_utils.syn_data import MemorizationReport, memorization_check  # noqa: E402


@needs_xgb
def test_memorization_method_label_column(mixed):
    train, holdout = mixed.iloc[:36].reset_index(drop=True), mixed.iloc[36:].reset_index(drop=True)
    ff = ForestFlow(random_state=0, **TINY).fit(train, y="label")
    r = ff.memorization_check(train, ff.sample(30), holdout=holdout)
    assert isinstance(r, MemorizationReport)  # the class from tim_utils.syn_data
    assert r.reference == "holdout" and len(r.dcr_synthetic) == 30 and len(r.dcr_reference) == 12
    assert 0.0 <= r.closeness_score <= 1.0
    assert 0.0 <= r.authenticity <= 1.0 and r.authentic.shape == (30,) and "authenticity" in repr(r)

    copies = train.iloc[:20]
    rc = ff.memorization_check(train, copies, holdout)
    assert rc.exact_share_synthetic == 1.0 and rc.authenticity == 0.0
    assert rc.authenticity == memorization_check(train, copies, holdout).authenticity
    # The label is part of the record: copies with the other label are not exact copies.
    flipped = copies.assign(label=np.where(copies["label"] == "pos", "neg", "pos"))
    rf = ff.memorization_check(train, flipped, holdout)
    np.testing.assert_allclose(rf.dcr_synthetic[rf.nearest_index == np.arange(20)], 1 / 6)
    with pytest.raises(KeyError, match="label"):
        ff.memorization_check(train, copies.drop(columns="label"))


@needs_xgb
def test_memorization_method_separate_labels(mixed):
    X, y = mixed.drop(columns="label"), mixed["label"]
    Xtr, ytr, Xho, yho = X.iloc[:36], y.iloc[:36], X.iloc[36:], y.iloc[36:]
    ff = ForestFlow(random_state=0, **TINY).fit(Xtr, ytr)
    synthetic = ff.sample(25)  # (X, y) tuple
    r = ff.memorization_check(Xtr, synthetic, holdout=(Xho, yho), y=ytr)
    assert len(r.dcr_synthetic) == 25 and r.authentic.shape == (25,)
    # Same as the standalone function with the label as a column.
    ref = memorization_check(Xtr.assign(label=ytr), synthetic[0].assign(label=synthetic[1]),
                             Xho.assign(label=yho))
    np.testing.assert_allclose(r.dcr_synthetic, ref.dcr_synthetic)
    np.testing.assert_array_equal(r.authentic, ref.authentic)
    assert r.authenticity_reference == ref.authenticity_reference
    rc = ff.memorization_check((Xtr, ytr), (Xtr, ytr), (Xho, yho))
    assert rc.closeness_score > 0.95 and rc.authenticity == 0.0
    # The separate label is part of the record too: flipped labels are not exact copies.
    flipped = ff.memorization_check(Xtr, (Xtr, np.where(ytr == "pos", "neg", "pos")), (Xho, yho), y=ytr)
    assert flipped.exact_share_synthetic == 0.0
    with pytest.raises(ValueError, match="separate labels"):
        ff.memorization_check(Xtr, synthetic, y=None)
    with pytest.raises(ValueError, match="separate labels"):
        ff.memorization_check(Xtr, synthetic[0], y=ytr)
    with pytest.raises(ValueError, match="one value per row"):
        ff.memorization_check(Xtr, (synthetic[0], synthetic[1][:3]), y=ytr)
    with pytest.raises(ValueError, match="not both"):
        ff.memorization_check((Xtr, ytr), synthetic, y=ytr)

    unlabelled = ForestFlow(random_state=0, **TINY).fit(Xtr)
    with pytest.raises(ValueError, match="without separate labels"):
        unlabelled.memorization_check(Xtr, synthetic)
    with pytest.raises(TypeError, match="DataFrame"):
        unlabelled.memorization_check(Xtr.to_numpy(), synthetic[0])


@needs_xgb
def test_memorization_method_numpy_and_missing(mixed):
    X = mixed[["x", "count"]].to_numpy(dtype=float)
    ff = ForestFlow(int_cols=[1], random_state=0, **TINY).fit(X[:36])
    r = ff.memorization_check(X[:36], ff.sample(20), X[36:])
    assert len(r.dcr_synthetic) == 20 and not r.masked
    with pytest.raises(ValueError, match="columns"):
        ff.memorization_check(X[:36], np.c_[X[:5], X[:5]])
    with pytest.warns(UserWarning, match="training data used in fit"):
        ff.memorization_check(X[:30], X[:5])

    df = mixed.drop(columns="label").astype({"count": "Int64", "flag": "boolean"})
    df.loc[::4, "x"] = np.nan
    df.loc[2::6, "colour"] = np.nan
    df.loc[5, :] = pd.NA  # dropped by fit and by the check
    train, holdout = df.iloc[:36].reset_index(drop=True), df.iloc[36:].reset_index(drop=True)
    ff = ForestFlow(random_state=0, **TINY).fit(train)
    r = ff.memorization_check(train, ff.sample(30), holdout)
    assert r.masked and len(r.dcr_reference) == len(holdout)
    rc = ff.memorization_check(train, train.iloc[[6, 7]].fillna({"x": 0.0, "colour": "red"}))
    np.testing.assert_array_equal(rc.nearest_index, [6, 7])
    assert rc.reference == "train-loo" and len(rc.dcr_reference) == len(train) - 1


@needs_xgb
def test_memorization_method_uses_fitted_column_types(mixed):
    """Numeric codes fitted as categorical / binary are compared by match / mismatch."""
    X = np.c_[mixed["x"], mixed["count"], (mixed["count"] > 2) * 5.0]  # all float; 1: codes, 2: binary 0 / 5
    ff = ForestFlow(cat_cols=[1], bin_cols=[2], random_state=0, **TINY).fit(X[:36])
    synth = ff.sample(20)
    r = ff.memorization_check(X[:36], synth, X[36:])
    ref = memorization_check(X[:36], synth, X[36:], cat_cols=[1, 2])
    np.testing.assert_allclose(r.dcr_synthetic, ref.dcr_synthetic)
    np.testing.assert_allclose(r.dcr_reference, ref.dcr_reference)
    np.testing.assert_array_equal(r.authentic, ref.authentic)
    # Copies with the code shifted by one: a full mismatch on 1 of 3 columns for
    # the fitted (categorical) kind, 1 / range of it if compared numerically.
    shifted = X[:36].copy()
    shifted[:, 1] = (shifted[:, 1] + 1) % 6
    rs = ff.memorization_check(X[:36], shifted, X[36:])
    np.testing.assert_allclose(rs.dcr_synthetic, memorization_check(X[:36], shifted, cat_cols=[1, 2]).dcr_synthetic)
    plain = memorization_check(X[:36], shifted, X[36:])  # dtype detection alone: all numeric
    assert rs.dcr_synthetic.mean() > plain.dcr_synthetic.mean() + 0.05
