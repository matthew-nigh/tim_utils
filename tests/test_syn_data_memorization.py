"""Tests for tim_utils.syn_data.memorization (distance to closest record, Gower authenticity).

The memorization check needs numpy / pandas only: these tests run without torch
and without xgboost. Tests of ForestFlow.memorization_check, the thin wrapper
that passes the fitted column types, are in tests/test_forest_flow.py.
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tim_utils.syn_data import MemorizationReport, memorization_check


def _population(n, seed):
    """Fresh rows from one fixed mixed-type distribution."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({
        "x": x,
        "y": x + rng.normal(scale=0.5, size=n),
        "count": rng.integers(0, 6, n),
        "flag": rng.integers(0, 2, n).astype(bool),
        "colour": pd.Categorical(rng.choice(["red", "green", "blue"], n), categories=["blue", "green", "red"]),
        "kind": rng.choice(["a", "b"], n),
    })


def _with_missing(df, frac, seed):
    rng = np.random.default_rng(seed)
    df = df.astype({"count": "Int64", "flag": "boolean"})
    for c in df.columns:
        df.loc[rng.random(len(df)) < frac, c] = pd.NA if c in ("count", "flag") else np.nan
    return df


def test_memorization_flags_copies():
    train, holdout = _population(80, 0), _population(50, 1)
    idx = np.random.default_rng(2).integers(0, len(train), 60)
    copies = train.iloc[idx].reset_index(drop=True)
    r = memorization_check(train, copies, holdout)
    assert isinstance(r, MemorizationReport) and r.reference == "holdout" and not r.masked
    assert r.closeness_score > 0.95
    assert r.exact_share_synthetic == 1.0 and r.exact_share_reference == 0.0
    assert r.near_share_synthetic == 1.0
    np.testing.assert_array_equal(r.nearest_index, idx)  # points at the copied training rows
    np.testing.assert_array_equal(r.dcr_synthetic, 0.0)
    assert len(r.dcr_reference) == len(holdout)


def test_memorization_fresh_rows_not_flagged():
    train, holdout, fresh = _population(150, 0), _population(100, 1), _population(150, 2)
    r = memorization_check(train, fresh, holdout)
    assert 0.35 < r.closeness_score < 0.65
    assert r.exact_share_synthetic == 0.0
    assert r.near_share_synthetic < 0.15
    # Without holdout: leave-one-out reference on the training rows.
    loo = memorization_check(train, fresh)
    assert loo.reference == "train-loo" and len(loo.dcr_reference) == len(train)
    assert 0.35 < loo.closeness_score < 0.65
    assert "leave-one-out" in repr(loo)


def test_memorization_partial_copies_show_in_tail():
    train, holdout, fresh = _population(150, 0), _population(100, 1), _population(150, 2)
    synth = pd.concat([train.iloc[:15], fresh.iloc[15:]], ignore_index=True)  # 10% copies
    r = memorization_check(train, synth, holdout)
    assert r.exact_share_synthetic == pytest.approx(0.1) and r.exact_share_reference == 0.0
    assert r.near_share_synthetic > r.near_share_reference + 0.05
    summary = r.summary()
    assert list(summary.index) == ["synthetic", "holdout"]
    assert {"n", "exact", "near", "median", "mean"} <= set(summary.columns)
    assert summary.loc["synthetic", "n"] == 150 and summary.loc["synthetic", "exact"] == pytest.approx(0.1)
    text = repr(r)
    assert "closeness_score" in text and "exact copies: 10.0%" in text


def test_memorization_gower_by_hand():
    train = pd.DataFrame({"x": [0.0, 10.0], "k": [1, 3], "b": [True, False],
                          "c": pd.Categorical(["a", "b"]), "s": ["u", None]})
    synth = pd.DataFrame({"x": [2.5], "k": [3], "b": [True], "c": ["b"], "s": ["u"]})
    holdout = pd.DataFrame({"x": [20.0], "k": [1], "b": [True], "c": ["new"], "s": ["u"]})
    r = memorization_check(train, synth, holdout, match_missing=False)
    # row 0: (0.25 + 1 + 0 + 1 + 0) / 5 = 0.45; row 1: (0.75 + 0 + 1 + 0) / 4, "s" missing there
    assert r.dcr_synthetic[0] == pytest.approx(0.4375) and r.nearest_index[0] == 1
    # x beyond the training range counts 1 at most; unseen category is a mismatch
    assert r.dcr_reference[0] == pytest.approx((1 + 0 + 0 + 1 + 0) / 5)
    assert r.closeness_score == 0.0  # the held-out row is closer than the synthetic one
    # Same distances for numpy input with the categorical columns named explicitly.
    num = train.assign(c=[0, 1], s=[0, np.nan], b=[1, 0]).to_numpy(dtype=float)
    r2 = memorization_check(num, np.array([[2.5, 3, 1, 1, 0]]), cat_cols=[2, 3, 4], match_missing=False)
    assert r2.dcr_synthetic[0] == pytest.approx(0.4375)


def test_memorization_missing_values_are_matched():
    """Complete synthetic rows vs incomplete real rows: masking restores calibration."""
    train = _with_missing(_population(200, 0), 0.2, 10)
    holdout = _with_missing(_population(120, 1), 0.2, 11)
    fresh = _population(200, 2).astype({"count": "Int64", "flag": "boolean"})
    r = memorization_check(train, fresh, holdout)
    assert r.masked and "missingness patterns" in repr(r)
    assert 0.35 < r.closeness_score < 0.65
    unmasked = memorization_check(train, fresh, holdout, match_missing=False)
    assert not unmasked.masked and unmasked.closeness_score < r.closeness_score - 0.1
    assert memorization_check(train, fresh, holdout, random_state=1).closeness_score != r.closeness_score
    # Synthetic data with missing values of their own are used as they are.
    assert not memorization_check(train, _with_missing(_population(50, 3), 0.2, 12), holdout).masked
    # Copies of the observed training values are still flagged, though with
    # heavy missingness many real rows match some training row exactly too.
    rc = memorization_check(train, train.fillna(fresh), holdout)
    assert rc.exact_share_synthetic == 1.0 > rc.exact_share_reference
    train, holdout = _with_missing(_population(200, 0), 0.1, 10), _with_missing(_population(120, 1), 0.1, 11)
    rc = memorization_check(train, train.fillna(fresh), holdout)
    assert rc.masked and rc.closeness_score > 0.75
    assert rc.exact_share_synthetic == 1.0 and rc.exact_share_reference < 0.5


def test_memorization_drops_empty_rows_and_keeps_positions():
    train = _population(30, 0).astype({"count": "Int64", "flag": "boolean"})
    train.loc[3, :] = pd.NA  # no observed value: not a record
    holdout = _population(20, 1).astype({"count": "Int64", "flag": "boolean"})
    holdout.loc[0, :] = pd.NA
    r = memorization_check(train, train.iloc[[10, 20]], holdout)
    np.testing.assert_array_equal(r.nearest_index, [10, 20])  # positions in the training data as given
    assert len(r.dcr_reference) == 19


def test_memorization_input_validation():
    train, synth = _population(20, 0), _population(10, 1)
    with pytest.raises(KeyError, match="lacks"):
        memorization_check(train, synth.drop(columns="kind"))
    with pytest.raises(ValueError, match="columns"):
        memorization_check(train.to_numpy(), synth.to_numpy()[:, :3])
    with pytest.raises(ValueError, match="2-dimensional"):
        memorization_check(np.arange(5.0), synth)
    with pytest.raises(ValueError, match="near_quantile"):
        memorization_check(train, synth, near_quantile=1.5)
    with pytest.raises(ValueError, match="no rows"):
        memorization_check(train, synth.iloc[:0])
    with pytest.raises(ValueError, match="two without holdout"):
        memorization_check(train.iloc[:1], synth)
    with pytest.raises(ValueError, match="holdout has no rows"):
        memorization_check(train, synth, synth.iloc[:0])
    with pytest.raises(TypeError, match="numeric"):
        memorization_check(train, synth.assign(x="oops"))
    with pytest.raises(KeyError, match="cat_cols"):
        memorization_check(train, synth, cat_cols=["nope"])
    # Extra columns and a different column order in synthetic are fine.
    r = memorization_check(train, synth[synth.columns[::-1]].assign(extra=1))
    assert len(r.dcr_synthetic) == 10


def _gower_matrix(a, b, train):
    """Brute-force Gower distances between the rows of a and b (columns of _population)."""
    total, count = np.zeros((len(a), len(b))), np.zeros((len(a), len(b)))
    for c in ("x", "y", "count"):
        t = train[c].to_numpy(dtype=float, na_value=np.nan)
        u, v = (f[c].to_numpy(dtype=float, na_value=np.nan) for f in (a, b))
        d = np.minimum(np.abs(u[:, None] - v[None, :]) / (np.nanmax(t) - np.nanmin(t)), 1.0)
        observed = ~np.isnan(d)
        total += np.where(observed, d, 0.0)
        count += observed
    for c in ("flag", "colour", "kind"):
        u, v = (f[c].astype(object).to_numpy() for f in (a, b))
        u, v = np.where(pd.isna(u), None, u), np.where(pd.isna(v), None, v)
        observed = (u != None)[:, None] & (v != None)[None, :]  # noqa: E711
        total += (u[:, None] != v[None, :]) & observed
        count += observed
    return np.where(count > 0, total / np.maximum(count, 1), 1.0)


def _direct_authenticity(train, synth, holdout=None):
    """Alaa et al. (2022) authenticity straight from the definition."""
    T = _gower_matrix(train, train, train)
    np.fill_diagonal(T, np.inf)
    d_r = T.min(axis=1)  # each training record to its closest other one

    def flags(rows):
        D = _gower_matrix(rows, train, train)
        i_star = D.argmin(axis=1)
        return D.min(axis=1) > d_r[i_star] + 1e-10  # ties are unauthentic

    syn = flags(synth)
    if holdout is not None:
        return syn, flags(holdout).mean()
    ref = []
    for i in range(len(train)):  # training row i vs a "generator" trained without it
        i_star = T[i].argmin()
        others = T[i_star].copy()
        others[i] = np.inf
        ref.append(T[i, i_star] > others.min() + 1e-10)
    return syn, np.mean(ref)


def test_authenticity_matches_direct_computation():
    train, holdout = _population(120, 0), _population(60, 1)
    synth = pd.concat([train.iloc[:20], _population(80, 2)], ignore_index=True)
    for ho in (holdout, None):
        r = memorization_check(train, synth, ho)
        flags, ref = _direct_authenticity(train, synth, ho)
        np.testing.assert_array_equal(r.authentic, flags)
        assert r.authenticity == pytest.approx(flags.mean())
        assert r.authenticity_reference == pytest.approx(ref)
        assert not r.authentic[:20].any()  # the copies
        T = _gower_matrix(train, train, train)
        np.fill_diagonal(T, np.inf)
        np.testing.assert_allclose(r.nearest_loo_dcr, T.min(axis=1)[r.nearest_index])
    # Missing values in training, synthetic and held-out rows (no masking): cells
    # missing in either row are skipped, also between training records.
    train, holdout = _with_missing(_population(120, 0), 0.15, 10), _with_missing(_population(60, 1), 0.15, 11)
    synth = _with_missing(_population(80, 2), 0.15, 12)
    for ho in (holdout, None):
        r = memorization_check(train, synth, ho)
        assert not r.masked
        flags, ref = _direct_authenticity(train, synth, ho)
        np.testing.assert_array_equal(r.authentic, flags)
        assert r.authenticity_reference == pytest.approx(ref)


def test_authenticity_ties_by_hand():
    train = pd.DataFrame({"x": [0.0, 1.0, 3.0]})  # range 3; closest-other distances 1/3, 1/3, 2/3
    synth = pd.DataFrame({"x": [0.5, 2.0, -1.0, -2.0, 5.0, 5.5]})
    r = memorization_check(train, synth, pd.DataFrame({"x": [10.0]}))
    # 0.5: 1/6 <= 1/3; 2.0: equidistant from 1 and 3, i* = 1 (first), 1/3 <= 1/3 (tie);
    # -1: 1/3 <= 1/3 (tie); -2: 2/3 > 1/3; 5: 2/3 <= 2/3 (tie); 5.5: 5/6 > 2/3
    np.testing.assert_array_equal(r.authentic, [False, False, False, True, False, True])
    np.testing.assert_array_equal(r.nearest_index, [0, 1, 0, 0, 2, 2])
    np.testing.assert_allclose(r.nearest_loo_dcr, [1 / 3, 1 / 3, 1 / 3, 1 / 3, 2 / 3, 2 / 3])
    assert r.authenticity == pytest.approx(2 / 6) and r.authenticity_reference == 1.0
    # Leave-one-out reference: row 0 -> i* = 1, whose distance without rows 0, 1 is 2/3 >= 1/3;
    # row 1 -> i* = 0, distance to {3} is 1 >= 1/3; row 2 -> i* = 1, distance to {0} is 1/3 < 2/3.
    assert memorization_check(train, synth).authenticity_reference == pytest.approx(1 / 3)
    # Too few training rows for the score: NaN, the DCR numbers are unaffected.
    small = memorization_check(train.iloc[:1], synth, train.iloc[1:])
    assert np.isnan(small.authenticity) and np.isnan(small.authenticity_reference) and small.authentic is None
    assert small.closeness_score == memorization_check(train.iloc[:1], synth, train.iloc[1:]).closeness_score
    assert np.isnan(memorization_check(train.iloc[:2], synth).authenticity_reference)
    assert "authenticity = nan" in repr(small)


def test_authenticity_copies_and_fresh_rows():
    train, holdout, fresh = _population(300, 0), _population(150, 1), _population(300, 2)
    copies = memorization_check(train, train.sample(200, replace=True, random_state=0), holdout)
    assert copies.authenticity == 0.0 and copies.authenticity_reference > 0.25
    r = memorization_check(train, fresh, holdout)
    assert 0.2 < r.authenticity < 0.6  # an ideal generator does not score 1 ...
    assert abs(r.authenticity - r.authenticity_reference) < 0.15  # ... but like unseen real rows
    loo = memorization_check(train, fresh)
    assert abs(loo.authenticity_reference - r.authenticity_reference) < 0.15
    assert loo.authenticity == r.authenticity  # does not depend on the reference rows
    half = fresh.copy()
    half.iloc[:150] = train.iloc[:150].to_numpy()
    rh = memorization_check(train, half, holdout)
    assert not rh.authentic[:150].any()
    assert rh.authenticity == pytest.approx(r.authentic[150:].sum() / 300)
    summary, text = r.summary(), repr(r)
    assert summary.loc["synthetic", "authentic"] == r.authenticity
    assert summary.loc["holdout", "authentic"] == r.authenticity_reference
    assert f"authenticity = {r.authenticity:.3f} vs {r.authenticity_reference:.3f}" in text
    # The DCR numbers do not depend on the authenticity computation.
    assert r.closeness_score == pytest.approx(memorization_check(train, fresh, holdout).closeness_score)


def test_authenticity_with_missing_values():
    train = _with_missing(_population(300, 0), 0.1, 10)
    holdout = _with_missing(_population(150, 1), 0.1, 11)
    fresh = _population(300, 2).astype({"count": "Int64", "flag": "boolean"})
    r = memorization_check(train, fresh, holdout)
    assert r.masked and abs(r.authenticity - r.authenticity_reference) < 0.15
    # Complete rows look farther from the training data: too lenient without masking.
    assert memorization_check(train, fresh, holdout, match_missing=False).authenticity > r.authenticity + 0.1
    # Copies of the observed training values are unauthentic, masked or not.
    assert memorization_check(train, train.fillna(fresh), holdout).authenticity == 0.0
    assert memorization_check(train, train.fillna(fresh), holdout, match_missing=False).authenticity < 0.05


def test_memorization_check_does_not_need_xgboost(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    assert memorization_check(_population(20, 0), _population(10, 1)).closeness_score >= 0


def test_import_and_use_without_torch_or_xgboost():
    """The check is importable and usable with torch and xgboost unavailable, and loads neither."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None; sys.modules['xgboost'] = None  # `import torch` now fails\n"
        "import numpy as np, pandas as pd\n"
        "import tim_utils.syn_data as sd\n"
        "from tim_utils.syn_data import memorization_check, MemorizationReport\n"
        "from tim_utils.syn_data.memorization import memorization_check as f\n"
        "assert f is memorization_check is sd.memorization_check\n"
        "df = pd.DataFrame({'x': np.arange(20.0), 'k': list('ab') * 10})\n"
        "r = memorization_check(df, df.iloc[:5], df.iloc[5:])\n"
        "assert isinstance(r, MemorizationReport) and r.exact_share_synthetic == 1.0\n"
        "print(sorted(m for m in ('torch', 'xgboost') if sys.modules.get(m) is not None))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_lazy_exports():
    import tim_utils.syn_data as sd
    import tim_utils.syn_data.memorization as mod

    assert sd.memorization is mod
    assert sd.memorization_check is mod.memorization_check
    assert sd.MemorizationReport is mod.MemorizationReport
    assert {"memorization", "memorization_check", "MemorizationReport"} <= set(sd.__all__) & set(dir(sd))
    assert mod.__all__ == ["memorization_check", "MemorizationReport"]
    # The ForestFlow module no longer carries a copy of the check.
    import tim_utils.forest_flow as ff

    assert not hasattr(ff, "memorization_check") and not hasattr(ff, "MemorizationReport")
