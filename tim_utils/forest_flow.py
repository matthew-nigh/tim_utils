"""Forest-Flow: tabular data generation by conditional flow matching with XGBoost.

Implementation of *Forest-Flow* from Jolicoeur-Martineau, Fatras and Kachman,
"Generating and Imputing Tabular Data via Diffusion and Flow-based
Gradient-Boosted Trees" (AISTATS 2024, arXiv:2309.09968), following the
behaviour of the official ``ForestDiffusion`` package (``diffusion_type="flow"``)
by Samsung SAIL Montreal (MIT licence). The code here is an independent
reimplementation; the official package is not imported.

How it works
------------
Columns are dummy-encoded (categoricals) and min-max scaled to [-1, 1]. The
training rows are duplicated ``n_noise`` times and paired with Gaussian noise
``z``. For each of the ``n_t`` noise levels ``t`` an XGBoost regressor learns the
I-CFM vector field ``x - z`` from ``x(t) = t * x + (1 - t) * z``. Sampling starts
from Gaussian noise and integrates the learned ODE from ``t = 0`` to ``t = 1``
with Euler steps. Generated values are then unscaled, integers rounded, numeric
columns clipped to the training range and dummies decoded to the nearest
category. With labels, one set of models is trained per label and labels are
sampled with their training frequencies.

XGBoost handles missing values natively, so training data may contain NaN: in
that case one regressor per column and noise level is trained, each on the rows
where that column is observed (as in the official package).

``xgboost`` is an optional dependency (``pip install "tim_utils[forest]"``). It
is imported only when :meth:`ForestFlow.fit` is called, so importing this module
is cheap.

Memorization check
------------------
:meth:`ForestFlow.memorization_check` measures how close synthetic rows are to
their closest training record, relative to real rows the model never saw, and
reports the authenticity score of Alaa et al. (2022, "How Faithful is your
Synthetic Data?") on the same Gower distances. It is a thin wrapper around
:func:`tim_utils.syn_data.memorization_check` (which works on the output of any
generator) that supplies the column types learned in :meth:`ForestFlow.fit`.
Neither needs xgboost or torch.
"""
import warnings
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

__all__ = ["ForestFlow"]

_XGB_HINT = (
    "ForestFlow requires the optional dependency 'xgboost'. Install it with "
    "`pip install \"tim_utils[forest]\"` (or `pip install xgboost`)."
)


def _import_xgboost():
    try:
        import xgboost
    except ImportError as exc:
        raise ImportError(_XGB_HINT) from exc
    return xgboost


def _make_rng(random_state):
    """``numpy.random.Generator`` from None / int / Generator / RandomState."""
    if isinstance(random_state, np.random.RandomState):
        return np.random.default_rng(random_state.randint(np.iinfo(np.int32).max))
    return np.random.default_rng(random_state)


def _fit_level(X1, t, n_noise, noise_seed, multi_output, xgb_params):
    """Train the regressor(s) for one label and one noise level ``t``.

    Module-level so joblib can pickle it. The noise is generated from
    ``noise_seed``, which is the same for every ``t`` of a label: as in the
    paper (Algorithm 1) and the official code, one noise matrix ``Z`` is shared
    by all noise levels.
    """
    xgb = _import_xgboost()
    x1 = np.tile(X1, (n_noise, 1))
    x0 = np.random.default_rng(noise_seed).standard_normal(x1.shape)
    xt = t * x1 + (1.0 - t) * x0  # NaN in x1 stays NaN: XGBoost treats it as missing
    target = x1 - x0
    if multi_output:
        model = xgb.XGBRegressor(**xgb_params)
        model.fit(xt, target)
        return model
    models = []
    for k in range(target.shape[1]):
        observed = ~np.isnan(target[:, k])
        if not observed.any():
            models.append(None)
            continue
        model = xgb.XGBRegressor(**xgb_params)
        model.fit(xt[observed], target[observed, k])
        models.append(model)
    return models


class _Column:
    """Encoding information for one modelled column."""

    __slots__ = ("name", "kind", "dtype", "lo", "hi", "categories", "start", "stop")

    def __init__(self, name, kind, dtype):
        self.name = name
        self.kind = kind  # "num", "int", "bin" or "cat"
        self.dtype = dtype
        self.lo = self.hi = None  # training range (numeric kinds)
        self.categories = None  # pd.Index of observed categories (kind "cat")
        self.start = self.stop = None  # slice of the encoded matrix


class ForestFlow(BaseEstimator):
    """Forest-Flow generator for mixed-type tabular data (requires ``xgboost``).

    Parameters
    ----------
    n_t : int, default=50
        Number of noise levels. Sampling uses ``n_t - 1`` Euler steps, one
        XGBoost model (set) per step.
    n_noise : int, default=100
        Number of noise draws per training row (``duplicate_K`` in the official
        package). The most important quality knob; memory per model grows as
        ``n_noise * n_rows * n_columns``.
    n_estimators, max_depth, learning_rate, reg_lambda, reg_alpha, subsample, tree_method
        XGBoost hyperparameters. Defaults follow the official package: 100
        trees, depth 7, learning rate 0.3, no L1/L2 penalty, no subsampling,
        ``"hist"``.
    xgb_params : dict, optional
        Extra keyword arguments for ``xgboost.XGBRegressor`` (e.g.
        ``{"device": "cuda"}``); they override the parameters above.
    cat_cols, int_cols, bin_cols : list of column names or positions, optional
        Categorical, integer and binary columns. If None, they are detected from
        the DataFrame dtypes: categorical / object / string -> categorical,
        integer -> integer, bool -> binary; everything else must be numeric.
        An explicit list replaces detection for that kind only. For numpy
        input, categorical columns must be given explicitly. Categoricals are
        dummy-encoded and decoded to the nearest category; integer and binary
        columns are rounded and clipped to their training range.
    multi_output : bool, default=True
        Train one multi-output regressor per noise level when the training data
        have no missing values (``p_in_one`` in the official package). With
        missing values, or if False, one regressor per column and level is used.
    eps : float, default=1e-3
        Smallest training noise level; models are trained at
        ``linspace(eps, 1, n_t)``.
    n_jobs : int, default=-1
        Number of joblib workers used to train the models in parallel (-1: all
        CPUs). Each XGBoost model itself uses one thread unless ``xgb_params``
        sets ``n_jobs``.
    random_state : int, numpy Generator or None, default=None
        Seed for the training noise, XGBoost and the default sampling stream.
        With a fixed seed, ``fit`` followed by ``sample`` is reproducible.

    Attributes
    ----------
    models_ : list
        ``models_[label][step]`` is an ``XGBRegressor`` (multi-output) or a list
        with one regressor per encoded column.
    classes_ : ndarray or None
        Label values when fitted with ``y``.
    class_prior_ : ndarray
        Training frequency of each label (``[1.0]`` without labels).
    n_features_in_ : int
        Number of feature columns (excluding a label column).
    n_train_ : int
        Number of training rows used (after dropping entirely missing rows);
        the default ``n_samples`` of :meth:`sample`.
    feature_names_in_ : ndarray
        Column names, only when fitted on a DataFrame.
    multi_output_ : bool
        Whether one multi-output regressor per level was trained.

    Notes
    -----
    The trees are deliberately unregularised and see every training row many
    times, so samples can lie close to real rows. Before sharing synthetic data
    from confidential tables, run :meth:`memorization_check` (distance to
    closest record compared with real held-out rows; see
    :func:`tim_utils.syn_data.memorization_check`).

    Examples
    --------
    >>> ff = ForestFlow(random_state=0).fit(df)                 # doctest: +SKIP
    >>> synth = ff.sample(500)                                   # doctest: +SKIP
    >>> ff.memorization_check(df, synth, holdout=df_holdout)    # doctest: +SKIP
    >>> ff = ForestFlow(random_state=0).fit(df, y="species")    # doctest: +SKIP
    >>> synth = ff.sample(500)   # label column sampled by training frequency
    """

    def __init__(self, n_t=50, n_noise=100, *, n_estimators=100, max_depth=7, learning_rate=0.3,
                 reg_lambda=0.0, reg_alpha=0.0, subsample=1.0, tree_method="hist", xgb_params=None,
                 cat_cols=None, int_cols=None, bin_cols=None, multi_output=True, eps=1e-3,
                 n_jobs=-1, random_state=None):
        self.n_t = n_t
        self.n_noise = n_noise
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.subsample = subsample
        self.tree_method = tree_method
        self.xgb_params = xgb_params
        self.cat_cols = cat_cols
        self.int_cols = int_cols
        self.bin_cols = bin_cols
        self.multi_output = multi_output
        self.eps = eps
        self.n_jobs = n_jobs
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        """Fit the per-noise-level XGBoost models.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_samples, n_features)
            Training data; may contain missing values (NaN / None / pd.NA).
            Rows that are entirely missing are dropped.
        y : array-like of shape (n_samples,), column name of ``X``, or None
            Optional class labels (no missing values). One set of models is
            trained per label. If ``y`` names a column of the DataFrame ``X``,
            that column is the label and :meth:`sample` returns it in place;
            otherwise :meth:`sample` returns ``(X, y)``.

        Returns
        -------
        self : ForestFlow
        """
        _import_xgboost()  # fail early with the install hint
        self._check_params()

        self._input_kind = "frame" if isinstance(X, pd.DataFrame) else "array"
        if self._input_kind == "frame":
            df = X.copy()
            if not df.columns.is_unique:
                raise ValueError("ForestFlow needs unique column names.")
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"X must be 2-dimensional, got shape {arr.shape}.")
            self._array_dtype = arr.dtype
            df = pd.DataFrame(arr)
            if arr.dtype == object:
                df = df.infer_objects()

        # ---- labels
        self._y_mode = None
        labels = None
        if y is not None:
            if self._input_kind == "frame" and not isinstance(y, (pd.Series, np.ndarray, list, tuple)) \
                    and pd.api.types.is_hashable(y) and y in df.columns:
                self._y_mode = "column"
                self._y_name = y
                self._y_position = df.columns.get_loc(y)
                self._y_dtype = df[y].dtype
                labels = df.pop(y)
            else:
                self._y_mode = "series" if isinstance(y, pd.Series) else "array"
                self._y_name = y.name if isinstance(y, pd.Series) else None
                self._y_dtype = y.dtype if isinstance(y, pd.Series) else np.asarray(y).dtype
                labels = pd.Series(np.asarray(y))
                if len(labels) != len(df):
                    raise ValueError(f"y has {len(labels)} rows but X has {len(df)}.")
            labels = labels.reset_index(drop=True)
            if labels.isna().any():
                raise ValueError("y must not contain missing values (use a separate category instead).")
        df = df.reset_index(drop=True)
        if df.shape[1] == 0:
            raise ValueError("X has no feature columns.")

        self.n_features_in_ = df.shape[1]
        if self._input_kind == "frame":
            self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        # ---- drop rows with no observed value (as the official package does)
        all_missing = df.isna().all(axis=1).to_numpy()
        if all_missing.any():
            df = df.loc[~all_missing].reset_index(drop=True)
            if labels is not None:
                labels = labels.loc[~all_missing].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError("X has no rows with observed values.")
        self.n_train_ = len(df)

        self._columns = self._column_specs(df)
        Z = self._encode(df)  # scaled to [-1, 1], NaN where missing
        has_missing = bool(np.isnan(Z).any())
        self.multi_output_ = bool(self.multi_output) and not has_missing

        # ---- label groups
        if labels is None:
            self.classes_ = None
            self.class_prior_ = np.array([1.0])
            groups = [np.ones(len(df), dtype=bool)]
        else:
            try:
                codes, uniques = pd.factorize(labels, sort=True)
            except TypeError:  # unorderable mix of label types
                codes, uniques = pd.factorize(labels)
            self.classes_ = np.asarray(uniques)
            counts = np.bincount(codes, minlength=len(uniques))
            self.class_prior_ = counts / counts.sum()
            groups = [codes == j for j in range(len(uniques))]

        # ---- seeds: one noise seed per label (shared by all noise levels),
        # one XGBoost seed, and the default sampling stream.
        rng = _make_rng(self.random_state)
        noise_seeds = rng.integers(0, 2**63 - 1, size=len(groups))
        xgb_seed = int(rng.integers(0, 2**31 - 1))
        self._sample_rng = np.random.default_rng(rng.integers(0, 2**63 - 1))

        xgb_params = dict(
            objective="reg:squarederror", n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, reg_lambda=self.reg_lambda, reg_alpha=self.reg_alpha,
            subsample=self.subsample, tree_method=self.tree_method, random_state=xgb_seed, n_jobs=1,
        )
        xgb_params.update(self.xgb_params or {})

        # Only levels 0 .. n_t-2 are used by the Euler sampler (the official
        # package also trains a model at t = 1 that sampling never reaches).
        t_levels = np.linspace(self.eps, 1.0, self.n_t)[:-1]
        tasks = [(j, i) for j in range(len(groups)) for i in range(len(t_levels))]
        args = [(Z[groups[j]], t_levels[i], self.n_noise, int(noise_seeds[j]), self.multi_output_, xgb_params)
                for j, i in tasks]
        if self.n_jobs == 1:
            fitted = [_fit_level(*a) for a in args]
        else:
            from joblib import Parallel, delayed

            fitted = Parallel(n_jobs=self.n_jobs)(delayed(_fit_level)(*a) for a in args)

        self.models_ = [[None] * len(t_levels) for _ in groups]
        for (j, i), model in zip(tasks, fitted):
            self.models_[j][i] = model
        if not self.multi_output_:
            empty = sorted({self._encoded_names[k] for row in self.models_ for ms in row
                            for k, m in enumerate(ms) if m is None})
            if empty:
                warnings.warn(f"No observed values for {empty} within at least one label; their "
                              "velocity is set to 0 there (samples come from clipped noise).", stacklevel=2)
        return self

    def _check_params(self):
        if not isinstance(self.n_t, Integral) or self.n_t < 2:
            raise ValueError(f"n_t must be an integer >= 2, got {self.n_t!r}.")
        if not isinstance(self.n_noise, Integral) or self.n_noise < 1:
            raise ValueError(f"n_noise must be an integer >= 1, got {self.n_noise!r}.")
        if not 0 <= self.eps < 1:
            raise ValueError(f"eps must be in [0, 1), got {self.eps!r}.")

    # ------------------------------------------------------------ encoding
    def _resolve(self, refs, columns, what):
        if refs is None:
            return None
        if isinstance(refs, (str, Integral)) or not np.iterable(refs):
            refs = [refs]
        out = []
        for r in refs:
            if r in columns:
                out.append(r)
            elif isinstance(r, Integral) and 0 <= r < len(columns):
                out.append(columns[r])
            else:
                raise KeyError(f"{what} entry {r!r} is not a column name or position of X.")
        return out

    def _column_specs(self, df):
        columns = list(df.columns)
        explicit = {
            "cat": self._resolve(self.cat_cols, columns, "cat_cols"),
            "int": self._resolve(self.int_cols, columns, "int_cols"),
            "bin": self._resolve(self.bin_cols, columns, "bin_cols"),
        }
        assigned = {}
        for kind, cols in explicit.items():
            for c in cols or []:
                if assigned.get(c, kind) != kind:
                    raise ValueError(f"Column {c!r} is listed in both {assigned[c]}_cols and {kind}_cols.")
                assigned[c] = kind

        specs = []
        for c in columns:
            s = df[c]
            dtype = s.dtype
            if s.isna().all():
                raise ValueError(f"Column {c!r} has no observed values.")
            detected = self._detect_kind(c, dtype)
            if c in assigned:
                kind = assigned[c]
            elif explicit.get(detected) is not None:
                kind = "num"  # an explicit list replaces detection for that kind
            else:
                kind = detected
            if kind != "cat" and not (pdt.is_numeric_dtype(dtype) or pdt.is_bool_dtype(dtype)):
                raise TypeError(f"Column {c!r} has non-numeric dtype {dtype}; list it in cat_cols "
                                "or convert it to numbers.")
            specs.append(_Column(c, kind, dtype))
        return specs

    @staticmethod
    def _detect_kind(name, dtype):
        if isinstance(dtype, pd.CategoricalDtype):
            return "cat"
        if pdt.is_bool_dtype(dtype):
            return "bin"
        if pdt.is_object_dtype(dtype) or pdt.is_string_dtype(dtype):
            return "cat"
        if pdt.is_integer_dtype(dtype):
            return "int"
        if pdt.is_numeric_dtype(dtype):
            return "num"
        raise TypeError(f"Column {name!r} has unsupported dtype {dtype}; convert it to numbers or "
                        "categories first.")

    def _encode(self, df):
        """Dummy-encode and min-max scale to [-1, 1]; returns a new float array.

        Every block is built as a fresh array (never a view of pandas data), so
        nothing below writes into a read-only buffer (pandas >= 3 copy-on-write
        ``to_numpy()`` results are read-only).
        """
        blocks, names, pos = [], [], 0
        for col in self._columns:
            s = df[col.name]
            if col.kind == "cat":
                try:
                    codes, uniques = pd.factorize(s, sort=True)
                except TypeError:
                    codes, uniques = pd.factorize(s)
                col.categories = pd.Index(uniques)
                # Dummy coding with the first category as reference (drop_first,
                # as in the official package). A missing category stays missing
                # in all of its dummies, so XGBoost sees it as missing.
                block = (codes[:, None] == np.arange(1, len(uniques))[None, :]).astype(float)
                block[codes < 0] = np.nan
                names += [f"{col.name}={u}" for u in uniques[1:]]
            else:
                block = np.array(s.to_numpy(dtype=float, na_value=np.nan), dtype=float, copy=True)[:, None]
                col.lo, col.hi = float(np.nanmin(block)), float(np.nanmax(block))
                names.append(str(col.name))
            col.start, col.stop = pos, pos + block.shape[1]
            pos = col.stop
            blocks.append(block)
        E = np.concatenate(blocks, axis=1) if pos else np.empty((len(df), 0))
        if E.shape[1] == 0:
            raise ValueError("Nothing to model: every column is a single-category categorical.")
        self._encoded_names = names
        self._enc_lo = np.nanmin(E, axis=0)
        span = np.nanmax(E, axis=0) - self._enc_lo
        self._enc_span = np.where(span > 0, span, 1.0)
        return 2.0 * (E - self._enc_lo) / self._enc_span - 1.0

    def _decode(self, Z):
        """Unscale, round, clip and undo the dummy coding; returns a DataFrame."""
        E = (Z + 1.0) / 2.0 * self._enc_span + self._enc_lo
        out = {}
        for col in self._columns:
            if col.kind == "cat":
                dummies = E[:, col.start:col.stop]
                # Reference category wins unless some dummy exceeds 0.5 (official rule).
                scores = np.concatenate([np.full((len(E), 1), 0.5), dummies], axis=1)
                values = col.categories.take(np.argmax(scores, axis=1))
                out[col.name] = _restore_dtype(pd.Series(values), col.dtype)
            else:
                v = E[:, col.start]
                if col.kind in ("int", "bin"):
                    v = np.round(v)
                v = np.clip(v, col.lo, col.hi)
                out[col.name] = _restore_dtype(pd.Series(v), col.dtype)
        return pd.DataFrame(out)

    # -------------------------------------------------------------- sample
    def sample(self, n_samples=None, y=None, random_state=None):
        """Generate synthetic rows.

        Parameters
        ----------
        n_samples : int, optional
            Number of rows. Defaults to ``len(y)`` if ``y`` is given, otherwise
            to the number of training rows.
        y : array-like, optional
            Labels to condition on (only when fitted with ``y``). By default
            labels are drawn with their training frequencies.
        random_state : int, numpy Generator or None
            Seed for this call. If None, a stream seeded by the estimator's
            ``random_state`` at fit time is used, so successive calls differ but
            the whole fit/sample sequence is reproducible.

        Returns
        -------
        X_new : same type as the training ``X``
            DataFrame with the training column names and dtypes (and the label
            column in place if ``y`` was a column name), or a numpy array.
        y_new : ndarray or Series
            Only if fitted with ``y`` given as an array or Series.
        """
        check_is_fitted(self, "models_")
        rng = self._sample_rng if random_state is None else _make_rng(random_state)

        if y is not None:
            if self.classes_ is None:
                raise ValueError("y can only be given if the model was fitted with labels.")
            y_arr = np.asarray(y)
            if n_samples is not None and n_samples != len(y_arr):
                raise ValueError("n_samples and len(y) differ.")
            n_samples = len(y_arr)
            index = pd.Index(self.classes_)
            codes = index.get_indexer(y_arr)
            if (codes < 0).any():
                raise ValueError(f"Unknown labels in y: {sorted(set(y_arr[codes < 0].tolist()))}.")
        else:
            if n_samples is None:
                n_samples = self.n_train_
            if not isinstance(n_samples, Integral) or n_samples < 0:
                raise ValueError(f"n_samples must be a non-negative integer, got {n_samples!r}.")
            codes = rng.choice(len(self.class_prior_), size=n_samples, p=self.class_prior_)

        Z = self._solve(rng.standard_normal((n_samples, len(self._enc_lo))), codes)
        X_new = self._decode(Z)
        return self._format_output(X_new, codes)

    def _solve(self, Z, codes):
        """Euler integration of the learned ODE from t = 0 (noise) to t = 1 (data)."""
        n_steps = self.n_t - 1
        h = 1.0 / n_steps
        groups = [(j, codes == j) for j in range(len(self.models_))]
        groups = [(j, m) for j, m in groups if m.any()]
        for i in range(n_steps):
            v = np.zeros_like(Z)
            for j, mask in groups:
                models = self.models_[j][i]
                Zj = Z[mask]
                if self.multi_output_:
                    v[mask] = np.asarray(models.predict(Zj)).reshape(len(Zj), -1)
                else:
                    for k, model in enumerate(models):
                        if model is not None:
                            v[mask, k] = model.predict(Zj)
            Z = Z + h * v
        return Z

    def _format_output(self, X_new, codes):
        y_new = None
        if self.classes_ is not None:
            y_new = _restore_dtype(pd.Series(self.classes_[codes]), self._y_dtype)
        if self._input_kind == "frame":
            if self._y_mode == "column":
                X_new.insert(self._y_position, self._y_name, y_new)
                return X_new
        else:
            X_new = X_new.to_numpy()
            if self._array_dtype != object:
                X_new = X_new.astype(self._array_dtype)
        if self._y_mode is None:
            return X_new
        if self._y_mode == "series":
            return X_new, y_new.rename(self._y_name)
        return X_new, y_new.to_numpy()

    # ------------------------------------------------- memorization check
    def memorization_check(self, X, synthetic, holdout=None, *, y=None, near_quantile=0.05,
                           match_missing=True, random_state=0):
        """Distance-to-closest-record check: are synthetic rows too close to training rows?

        Thin wrapper around :func:`tim_utils.syn_data.memorization_check` (see
        there and :class:`tim_utils.syn_data.MemorizationReport` for the method
        and how to read the result, including the authenticity score of Alaa et
        al. 2022 on the same Gower distances). What the wrapper adds is the
        fitted model's view of the data:

        - the column kinds learned in :meth:`fit`: categorical and binary
          columns (including ``cat_cols`` / ``bin_cols`` given as numeric
          codes) are compared by match / mismatch, numeric and integer columns
          by ``|a - b| / range``;
        - the label, as one more categorical column, whether it was a column of
          ``X`` or given separately (then pass ``y`` and the synthetic and
          held-out data as ``(X, y)`` tuples, as returned by :meth:`sample`);
        - the training columns are selected and checked against the fitted
          ones, and training rows without any observed feature are dropped as
          in :meth:`fit` (with a warning if the row count does not match).

        Does not need xgboost or torch.

        Parameters
        ----------
        X : DataFrame or array-like
            The training data passed to :meth:`fit` (the model does not store
            it). Same format as in ``fit``: if ``y`` named a column, that column
            must be present.
        synthetic : DataFrame, array-like or tuple ``(X, y)``
            Synthetic rows, e.g. the output of :meth:`sample` as returned (a
            ``(X, y)`` tuple if the model was fitted with separate labels).
        holdout : DataFrame, array-like, tuple ``(X, y)`` or None
            Real rows from the same population that were *not* used for
            fitting (e.g. a test split made before fitting). Strongly
            recommended. If None, each training row's distance to its closest
            *other* training row (leave-one-out) is used as the reference.
        y : array-like, optional
            Training labels, required if the model was fitted with labels given
            separately (not as a column name). ``X`` may also be a tuple
            ``(X, y)``.
        near_quantile, match_missing, random_state
            As in :func:`tim_utils.syn_data.memorization_check`.

        Returns
        -------
        tim_utils.syn_data.MemorizationReport
            ``nearest_index`` refers to row positions in ``X`` as given.
        """
        from .syn_data.memorization import _as_frame, memorization_check

        check_is_fitted(self, "models_")
        separate = self._y_mode in ("series", "array")
        names = [col.name for col in self._columns]
        n_feat = len(names)

        def frame(data, labels, what):
            """Training columns (and label) of ``data`` as a frame with columns 0 .. k-1."""
            if isinstance(data, tuple):
                if len(data) != 2:
                    raise ValueError(f"{what} given as a tuple must be (X, y), got {len(data)} elements.")
                if labels is not None:
                    raise ValueError(f"Pass the labels of {what} either in a tuple or as y, not both.")
                data, labels = data
            if separate and labels is None:
                raise ValueError(f"The model was fitted with separate labels: pass {what} as a tuple (X, y) "
                                 "(as returned by sample()) or give y.")
            if not separate and labels is not None:
                raise ValueError(f"The model was fitted without separate labels, but labels were given for {what}.")
            if self._input_kind == "frame":
                if not isinstance(data, pd.DataFrame):
                    raise TypeError(f"The model was fitted on a DataFrame; {what} must be a DataFrame too.")
                wanted = names + ([self._y_name] if self._y_mode == "column" else [])
                missing = [c for c in wanted if c not in data.columns]
                if missing:
                    raise KeyError(f"{what} lacks the training columns {missing}.")
                df = data[wanted]
            else:
                df = _as_frame(data, what)
                if df.shape[1] != self.n_features_in_:
                    raise ValueError(f"{what} has {df.shape[1]} columns, the model was fitted on "
                                     f"{self.n_features_in_}.")
            df = pd.DataFrame({k: df.iloc[:, k].reset_index(drop=True) for k in range(df.shape[1])})
            if separate:
                labels = np.asarray(labels)
                if labels.ndim != 1 or len(labels) != len(df):
                    raise ValueError(f"The labels of {what} must be 1-dimensional with one value per row.")
                df[df.shape[1]] = pd.Series(labels)
            return df

        def observed_rows(df):
            """Rows with at least one observed feature, as in fit (the label alone is not a record)."""
            return ~df.iloc[:, :n_feat].isna().all(axis=1).to_numpy()

        train = frame(X, y, "X")
        synth = frame(synthetic, None, "synthetic")
        hold = None if holdout is None else frame(holdout, None, "holdout")
        keep = observed_rows(train)
        if keep.sum() != self.n_train_:
            warnings.warn(f"X has {int(keep.sum())} rows with observed values, but the model was trained on "
                          f"{self.n_train_}; pass the training data used in fit.", stacklevel=2)
        if hold is not None:
            hold = hold.loc[observed_rows(hold)].reset_index(drop=True)
        # Fitted kinds: categorical / binary columns and the label are compared by
        # match / mismatch, everything else (numeric, integer) by scaled difference.
        cat_cols = [k for k, col in enumerate(self._columns) if col.kind in ("cat", "bin")]
        if self._y_mode is not None:
            cat_cols.append(n_feat)
        report = memorization_check(train.loc[keep].reset_index(drop=True), synth, hold, cat_cols=cat_cols,
                                    near_quantile=near_quantile, match_missing=match_missing,
                                    random_state=random_state)
        report.nearest_index = np.flatnonzero(keep)[report.nearest_index]
        return report

def _restore_dtype(s, dtype):
    """Cast generated values back to the training dtype where possible."""
    try:
        return s.astype(dtype)
    except (TypeError, ValueError):
        return s
