"""Memorization check for synthetic tables: distance to closest record and authenticity.

Generator-agnostic companion to the alpha-precision / beta-recall metrics in
this package. :func:`memorization_check` measures how close synthetic rows are
to their closest training record (DCR), relative to real rows the generator
never saw, and reports the authenticity score of Alaa et al. (2022, "How
Faithful is your Synthetic Data?", Sec. 3.2.2) on the same Gower distances. See
:class:`MemorizationReport` for the fields and how to read them.

Unlike the other modules of :mod:`tim_utils.syn_data`, this one needs numpy and
pandas only: no torch, no xgboost, nothing fitted. It works on the output of any
generator. Models fitted with :class:`tim_utils.forest_flow.ForestFlow` can use
:meth:`~tim_utils.forest_flow.ForestFlow.memorization_check`, which calls
:func:`memorization_check` with the column types learned in ``fit``.

Relation to the existing authenticity score
-------------------------------------------
:func:`tim_utils.syn_data.compute_metrics` and
:func:`tim_utils.syn_data.compute_alpha_beta` also return an ``authenticity``
value; it is unchanged. Those follow the authors' reference code: Euclidean
nearest neighbours on the numeric arrays passed in, with the rule evaluated
for each *real* row and its nearest synthetic row. In the paper (and in the
authors' workflow for ``compute_alpha_beta``), those arrays are embeddings from
a one-class network fitted to the real data; ``compute_metrics`` fits such a
network (:class:`~tim_utils.syn_data.OneClassLayer`) for alpha-precision and
beta-recall, but computes its authenticity on ``X`` and ``Y`` as given. The
score here uses Gower distances on the raw columns (nothing fitted; categorical
and missing values handled directly; every column weighs the same), applies
the paper's rule to each *synthetic* row, and is reported next to the same
score for held-out real rows. The two numbers are therefore not comparable.
"""
from numbers import Integral, Real

import numpy as np
import pandas as pd
from pandas.api import types as pdt

__all__ = ["memorization_check", "MemorizationReport"]


def memorization_check(train, synthetic, holdout=None, *, cat_cols=None, near_quantile=0.05,
                       match_missing=True, random_state=0):
    """Distance-to-closest-record memorization check for any synthetic table.

    Works on the output of any generator: no fitted model, torch or xgboost
    needed (:meth:`tim_utils.forest_flow.ForestFlow.memorization_check` calls
    this function with the column types of a fitted model). For every
    synthetic row, it computes the Gower distance to the closest training
    record (DCR) and compares it with the same distance for real held-out rows
    (or, without ``holdout``, for each training row to its closest other
    training row). It also reports the authenticity score of Alaa et al.
    (2022) on the same distances. See :class:`MemorizationReport` for how to
    read the result. This Gower-distance authenticity is separate from (and
    not comparable with) the ``authenticity`` returned by
    :func:`~tim_utils.syn_data.compute_metrics` and
    :func:`~tim_utils.syn_data.compute_alpha_beta`, which is unchanged: see
    the Notes of :class:`MemorizationReport`.

    Column kinds are detected from the DataFrame dtypes, as in
    :class:`~tim_utils.forest_flow.ForestFlow`. Categorical, object, string and
    bool columns are compared by match / mismatch, numeric columns by
    ``|a - b| / range`` (range of the training column, capped at 1). Cells missing in either row are
    skipped, and the distance is the mean over the columns compared; complete
    synthetic rows are masked to match incomplete reference rows (see
    ``match_missing``). Include a label column like any other column.

    Parameters
    ----------
    train : DataFrame or array-like of shape (n_train, n_columns)
        The data the generator was trained on.
    synthetic : DataFrame or array-like
        Synthetic rows with the same columns (selected by name for DataFrames).
    holdout : DataFrame, array-like or None
        Real rows from the same population, not used for training. Strongly
        recommended; if None, a leave-one-out reference on ``train`` is used.
    cat_cols : list of column names or positions, optional
        Columns to compare by match / mismatch in addition to the detected
        ones (needed for categorical codes in numeric arrays).
    near_quantile : float, default=0.05
        Quantile of the reference DCRs below which a row counts as a near copy.
    match_missing : bool, default=True
        If the reference rows have missing values and the synthetic rows have
        none, mask each synthetic row with the missingness pattern of a random
        reference row (see Notes of :class:`MemorizationReport`). Synthetic data
        that contain missing values are used as they are.
    random_state : int, numpy Generator or None, default=0
        Seed for drawing those patterns (only used when masking applies).

    Returns
    -------
    MemorizationReport

    Examples
    --------
    >>> report = memorization_check(train_df, synth_df, holdout=test_df)  # doctest: +SKIP
    >>> report.closeness_score    # 0.5: as close to the training data as unseen real rows
    >>> report.authenticity, report.authenticity_reference   # Alaa et al.: compare the two
    """
    train = _as_frame(train, "train")
    if not train.columns.is_unique:
        raise ValueError("train needs unique column names.")
    columns = list(train.columns)
    if not columns:
        raise ValueError("train has no columns.")
    cats = set(_resolve_columns(cat_cols, columns, "cat_cols"))
    kinds = ["cat" if c in cats else _column_kind(c, train[c].dtype) for c in columns]

    def align(data, what):
        if isinstance(data, pd.DataFrame):
            missing = [c for c in columns if c not in data.columns]
            if missing:
                raise KeyError(f"{what} lacks the training columns {missing}.")
            df = data[columns]
        else:
            df = _as_frame(data, what)
            if df.shape[1] != len(columns):
                raise ValueError(f"{what} has {df.shape[1]} columns, train has {len(columns)}.")
        df = pd.DataFrame({k: df.iloc[:, k].reset_index(drop=True) for k in range(len(columns))})
        return df

    train_k = align(train, "train")
    keep = ~train_k.isna().all(axis=1).to_numpy()
    synth = align(synthetic, "synthetic")
    hold = None
    if holdout is not None:
        hold = align(holdout, "holdout")
        hold = hold.loc[~hold.isna().all(axis=1).to_numpy()].reset_index(drop=True)
    report = _memorization_report(train_k.loc[keep].reset_index(drop=True), synth, hold, kinds, near_quantile,
                                  match_missing, random_state)
    report.nearest_index = np.flatnonzero(keep)[report.nearest_index]
    return report


class MemorizationReport:
    """Result of :func:`memorization_check` (also returned by
    :meth:`tim_utils.forest_flow.ForestFlow.memorization_check`).

    DCR = Gower distance from a row to its closest training record, in [0, 1]
    (0: identical on every column compared; 1: maximally different on every
    column). The synthetic DCRs are compared with *reference* DCRs of real rows
    the generator did not see:

    - ``reference == "holdout"``: DCR of each held-out row to the training data.
      This is the reference to use: a generator that has learnt the
      distribution rather than the rows produces synthetic DCRs distributed
      like these.
    - ``reference == "train-loo"`` (no holdout given): DCR of each training row
      to its closest *other* training row. For i.i.d. data this approximates
      the held-out reference (n - 1 instead of n candidate rows). It is too
      small when the training data contain duplicated records (e.g.
      oversampling): duplicates have a leave-one-out DCR of 0, so the check
      becomes lenient.

    Attributes
    ----------
    closeness_score : float
        Probability that a synthetic row is closer to the training data than a
        reference row (ties count 1/2), i.e. on average a synthetic row is
        closer than this fraction of the reference rows. About 0.5: synthetic
        rows are as close as unseen real rows. Towards 1: closer, the model
        reproduces training rows. Below 0.5: farther, a fidelity issue rather
        than a privacy one.
    exact_share_synthetic, exact_share_reference : float
        Share of rows with DCR 0 (identical to a training record on every
        column compared). Real data with discrete columns have duplicates too,
        so compare the two; an excess for the synthetic rows means copying.
    near_threshold : float
        The ``near_quantile`` quantile of the reference DCRs.
    near_share_synthetic, near_share_reference : float
        Share of rows with DCR strictly below ``near_threshold``. The reference
        share is about ``near_quantile`` (less with ties). A clearly larger
        synthetic share means that some synthetic rows are near copies, even
        when the average (``closeness_score``) looks fine.
    authenticity : float
        Authenticity score A of Alaa et al. (2022), "How Faithful is your
        Synthetic Data?", Sec. 3.2.2, computed from the Gower DCRs: a synthetic
        row j with closest training record i* is *unauthentic* if
        ``DCR(j) <= nearest_loo_dcr[j]``, the distance from i* to its closest
        other training record (ties count as unauthentic, as in the paper). A
        is the share of authentic synthetic rows. Higher is better, but an
        ideal generator does **not** score 1: a fresh real row is often closer
        to its nearest training record than that record is to its own
        neighbours (about 0.4 in simulations with mixed columns, lower with
        many ties from discrete columns or missing values). Compare with
        ``authenticity_reference``. Copies lower A towards 0, roughly in
        proportion: ``authenticity / authenticity_reference`` is about the
        share of synthetic rows that are not copies.
    authenticity_reference : float
        The same score for the reference rows, i.e. what unseen real rows get.
        For ``reference == "train-loo"``, training row i counts as a row from a
        generator trained without it: it is compared with its closest other
        training record i*, and i*'s distance to the training data without i
        and i*. NaN with fewer than 2 training rows (3 for ``"train-loo"``).
    authentic : ndarray of bool, shape (n_synthetic,)
        Per synthetic row: authentic (True) or not; e.g.
        ``synth[~r.authentic]`` audits the flagged rows.
    nearest_loo_dcr : ndarray of shape (n_synthetic,)
        For each synthetic row, the distance from its closest training record
        to that record's closest *other* training record (``d_r,i*`` in the
        paper).
    dcr_synthetic : ndarray of shape (n_synthetic,)
        DCR of each synthetic row, in the order given.
    nearest_index : ndarray of shape (n_synthetic,)
        Position (row number) in the training data of each synthetic row's
        closest record; e.g. ``train.iloc[r.nearest_index[r.dcr_synthetic == 0]]``
        lists the copied training rows.
    dcr_reference : ndarray
        The reference DCRs.
    reference : {"holdout", "train-loo"}
    near_quantile : float
    masked : bool
        Whether the synthetic rows were given the missingness patterns of
        random reference rows before computing their DCR (``match_missing``).

    Notes
    -----
    Gower distances skip cells missing in either row, so a row with missing
    values is compared on fewer columns and tends to be closer to *some*
    training record. Complete synthetic rows (many generators, ForestFlow
    among them, never generate missing values) are therefore not comparable with incomplete reference
    rows: in simulations with 20% missing cells, an ideal generator scored
    about 0.25 instead of 0.5. With ``match_missing=True`` (default), when the
    reference rows have missing values and the synthetic rows have none, each
    synthetic row gets the missingness pattern of a randomly drawn reference
    row. This restores the calibration (about 0.5 for an ideal generator), at
    the price of less power with heavy missingness, because fewer columns are
    compared. Many exact matches on both sides are then normal.

    Authenticity uses the same Gower distances, and the same (masked, if
    ``masked``) synthetic rows, as the DCR. Differences from the paper:

    - The paper measures distances in the embedding of a one-class neural
      network fitted on the training data. Here they are Gower distances on
      the raw columns: no model to fit, deterministic, and categorical and
      missing values are handled directly, but all columns weigh the same,
      however informative or correlated.
    - Missing values: the distance ``d_r,i*`` between training records skips
      the cells missing in either record, exactly like the DCR. Training
      records are thus compared with each other with their own missingness,
      and the synthetic rows, masked with the missingness patterns of real
      reference rows, are compared with the training records likewise, so
      both sides of ``DCR(j) <= d_r,i*`` are distances between a real-looking
      incomplete row and the training data. Rows compared on fewer columns
      match exactly more often, and exact matches are ties, hence
      unauthentic: with heavy missingness, A drops for real and synthetic
      rows alike (about 0.2 at 20% missing cells in simulations). Without
      masking (``match_missing=False``), complete synthetic rows get a
      larger DCR than incomplete ones and A is too lenient.
    - Gower distances of discrete columns take few values, so ties
      (unauthentic by the paper's rule) are much more frequent than with
      continuous embeddings. If several training records are equally close
      to a synthetic row, i* is the first of them.
    - The paper's rule is applied per synthetic row.

    Relation to the ``authenticity`` of :func:`~tim_utils.syn_data.compute_metrics`
    and :func:`~tim_utils.syn_data.compute_alpha_beta` (unchanged, still
    returned by those functions): that score follows the authors' reference
    code. It uses Euclidean nearest neighbours on the numeric arrays passed in
    and loops over *real* rows, pairing each with its nearest synthetic row.
    For ``compute_alpha_beta`` those arrays are meant to be one-class
    embeddings, as in the paper. ``compute_metrics`` fits a one-class network
    (:class:`~tim_utils.syn_data.OneClassLayer`) but uses it for
    alpha-precision and beta-recall only; its authenticity is computed on
    ``X`` and ``Y`` as given. Neither needs or produces a held-out reference.
    The two scores measure related things on different distances with
    different pairings, so their values are not comparable; compare this
    score with ``authenticity_reference`` instead.

    Methods
    -------
    summary() : DataFrame with one row per group (synthetic, reference): number
        of rows, exact and near shares, authenticity and DCR quantiles.
    """

    _QUANTILES = (0.01, 0.05, 0.25, 0.5)

    def __init__(self, dcr_synthetic, nearest_index, dcr_reference, reference, near_quantile, masked=False, *,
                 nearest_loo_dcr=None, reference_nearest_loo_dcr=None):
        self.dcr_synthetic = dcr_synthetic
        self.nearest_index = nearest_index
        self.dcr_reference = dcr_reference
        self.reference = reference
        self.near_quantile = near_quantile
        self.masked = masked
        self.nearest_loo_dcr = nearest_loo_dcr

        # Authenticity (Alaa et al. 2022): a row is unauthentic if it is at
        # least as close to its closest training record i* as i* is to the
        # other training records (ties are unauthentic, as in the paper).
        def authentic(dcr, loo):
            if loo is None:
                return None, float("nan")
            flags = np.round(dcr, 12) > np.round(loo, 12)
            return flags, _share(flags)

        self.authentic, self.authenticity = authentic(dcr_synthetic, nearest_loo_dcr)
        self.authenticity_reference = authentic(dcr_reference, reference_nearest_loo_dcr)[1]

        # Round so that equal Gower distances computed in different orders tie.
        syn, ref = np.round(dcr_synthetic, 12), np.sort(np.round(dcr_reference, 12))
        if len(syn):
            below = np.searchsorted(ref, syn, side="left")  # reference rows closer than each synthetic row
            ties = np.searchsorted(ref, syn, side="right") - below
            self.closeness_score = float(np.mean(1.0 - (below + 0.5 * ties) / len(ref)))
        else:
            self.closeness_score = float("nan")
        self.exact_share_synthetic = _share(syn <= _EXACT_TOL)
        self.exact_share_reference = _share(ref <= _EXACT_TOL)
        self.near_threshold = float(np.quantile(ref, near_quantile))
        self.near_share_synthetic = _share(syn < self.near_threshold)
        self.near_share_reference = _share(ref < self.near_threshold)

    def summary(self):
        """One row per group: n, exact / near shares, authenticity, DCR quantiles and mean."""
        rows = {}
        for name, d, exact, near, auth in (
                ("synthetic", self.dcr_synthetic, self.exact_share_synthetic, self.near_share_synthetic,
                 self.authenticity),
                (self.reference, self.dcr_reference, self.exact_share_reference, self.near_share_reference,
                 self.authenticity_reference)):
            row = {"n": len(d), "exact": exact, "near": near, "authentic": auth}
            for q in self._QUANTILES:
                row["median" if q == 0.5 else f"q{round(q * 100):02d}"] = \
                    float(np.quantile(d, q)) if len(d) else float("nan")
            row["mean"] = float(np.mean(d)) if len(d) else float("nan")
            rows[name] = row
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "DCR"
        return out

    def __repr__(self):
        ref = ("held-out real rows" if self.reference == "holdout"
               else "training rows, leave-one-out (no holdout given)")
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
            table = self.summary().to_string()
        masked = ("\nsynthetic rows were given the missingness patterns of random reference rows "
                  "(match_missing)" if self.masked else "")
        return (
            f"MemorizationReport: Gower distance to closest training record (DCR)\n"
            f"reference: {ref}{masked}\n{table}\n"
            f"closeness_score = {self.closeness_score:.3f}  (P[synthetic DCR < reference DCR]; "
            f"0.5 = as close as unseen real rows, 1 = always closer)\n"
            f"exact copies: {self.exact_share_synthetic:.1%} of synthetic rows vs "
            f"{self.exact_share_reference:.1%} of reference rows\n"
            + (f"near copies: the reference {self.near_quantile:.0%} quantile is 0, see exact copies"
               if self.near_threshold <= _EXACT_TOL else
               f"near copies (DCR < {self.near_threshold:.4g}, the reference {self.near_quantile:.0%} quantile): "
               f"{self.near_share_synthetic:.1%} of synthetic rows vs {self.near_share_reference:.1%} of "
               f"reference rows")
            + f"\nauthenticity = {self.authenticity:.3f} vs {self.authenticity_reference:.3f} for reference rows  "
              f"(Alaa et al. 2022: share of rows farther from their closest training record than that "
              f"record is from the other training records; copies score 0)"
        )


# --------------------------------------------------------- Gower distances
_EXACT_TOL = 1e-9  # Gower distance treated as an exact copy
_CHUNK = 2 ** 21  # pairwise distances held in memory at once (per array)


def _share(mask):
    return float(np.mean(mask)) if len(mask) else float("nan")


def _as_frame(X, what):
    """DataFrame view of ``X`` (DataFrame or 2-d array-like), with a RangeIndex."""
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"{what} must be 2-dimensional, got shape {arr.shape}.")
    df = pd.DataFrame(arr)
    return df.infer_objects() if arr.dtype == object else df


def _gower_encode(frames, kinds):
    """Encode aligned frames for Gower distances.

    Returns, per frame, a float matrix of numeric columns (NaN = missing) and an
    int matrix of categorical codes (-1 = missing, codes shared by all frames),
    plus the training range of each numeric column (``frames[0]`` is training).
    """
    num_idx = [k for k, kind in enumerate(kinds) if kind == "num"]
    cat_idx = [k for k, kind in enumerate(kinds) if kind == "cat"]
    lengths = [len(f) for f in frames]
    nums = [np.empty((n, len(num_idx))) for n in lengths]
    cats = [np.empty((n, len(cat_idx)), dtype=np.intp) for n in lengths]
    ranges = np.empty(len(num_idx))
    for j, k in enumerate(num_idx):
        for f, out in zip(frames, nums):
            try:
                out[:, j] = f[k].to_numpy(dtype=float, na_value=np.nan)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"Column {k} is compared as numeric but has non-numeric values "
                                f"(dtype {f[k].dtype}); compare it as categorical (cat_cols).") from exc
        train = nums[0][:, j]
        if np.isinf(np.concatenate([o[:, j] for o in nums])).any():
            raise ValueError(f"Column {k} contains infinite values.")
        if np.isnan(train).all():
            raise ValueError(f"Column {k} has no observed values in the training data.")
        ranges[j] = np.nanmax(train) - np.nanmin(train)
    for j, k in enumerate(cat_idx):
        values = np.concatenate([f[k].to_numpy(dtype=object) for f in frames])
        values[pd.isna(values)] = None  # NaN / None / pd.NA / NaT -> one missing marker
        codes, _ = pd.factorize(values)
        for out, part in zip(cats, np.split(codes, np.cumsum(lengths)[:-1])):
            out[:, j] = part
    return nums, cats, ranges


def _nearest(q_num, q_cat, r_num, r_cat, ranges, exclude_self=False, second=False):
    """Gower distance from each query row to its closest reference row.

    Returns ``(distance, index)``, plus the distance to the second-closest
    reference row with ``second`` (inf if there is none). A pair of rows with
    no column observed in both has distance 1. With ``exclude_self`` (query is
    the reference), a row is not matched with itself. Ties go to the first
    reference row. Works in chunks of query rows to bound memory.
    """
    n_q, n_r = len(q_num), len(r_num)
    dist_out = np.empty(n_q)
    idx_out = np.zeros(n_q, dtype=np.intp)
    dist2_out = np.full(n_q, np.inf) if second else None
    num_nan = [np.isnan(q_num[:, j]).any() or np.isnan(r_num[:, j]).any() for j in range(q_num.shape[1])]
    cat_nan = [(q_cat[:, j] < 0).any() or (r_cat[:, j] < 0).any() for j in range(q_cat.shape[1])]
    step = max(1, _CHUNK // max(n_r, 1))
    for s in range(0, n_q, step):
        e = min(n_q, s + step)
        total = np.zeros((e - s, n_r))
        count = np.zeros((e - s, n_r)) if any(num_nan) or any(cat_nan) else None
        n_full = 0  # columns compared for every pair (no missing values)
        for j, rng in enumerate(ranges):
            d = np.abs(q_num[s:e, j, None] - r_num[None, :, j])
            if rng > 0:
                d /= rng
                np.minimum(d, 1.0, out=d)  # held-out values outside the training range
            else:  # constant training column: match / mismatch
                d = np.where(d > 0, 1.0, d)
            if num_nan[j]:
                observed = ~np.isnan(d)
                total += np.where(observed, d, 0.0)
                count += observed
            else:
                total += d
                n_full += 1
        for j in range(q_cat.shape[1]):
            a, b = q_cat[s:e, j, None], r_cat[None, :, j]
            if cat_nan[j]:
                observed = (a >= 0) & (b >= 0)
                total += (a != b) & observed
                count += observed
            else:
                total += a != b
                n_full += 1
        if count is None:
            dist = total / n_full
        else:
            count += n_full
            dist = np.divide(total, count, out=np.ones_like(total), where=count > 0)
        if exclude_self:
            dist[np.arange(e - s), np.arange(s, e)] = np.inf
        rows = np.arange(e - s)
        idx = np.argmin(dist, axis=1)
        idx_out[s:e] = idx
        dist_out[s:e] = dist[rows, idx]
        if second and n_r > 1:
            dist[rows, idx] = np.inf
            dist2_out[s:e] = dist.min(axis=1)
    if second:
        return dist_out, idx_out, dist2_out
    return dist_out, idx_out


def _memorization_report(train, synthetic, holdout, kinds, near_quantile, match_missing, random_state):
    """Core of the memorization check on frames with columns ``0 .. k-1``."""
    if not isinstance(near_quantile, Real) or isinstance(near_quantile, bool) or not 0 < near_quantile < 1:
        raise ValueError(f"near_quantile must be in (0, 1), got {near_quantile!r}.")
    if len(synthetic) == 0:
        raise ValueError("synthetic has no rows.")
    if len(train) < (1 if holdout is not None else 2):
        raise ValueError("The training data need at least one row with observed values "
                         "(two without holdout, for the leave-one-out reference).")
    if holdout is not None and len(holdout) == 0:
        raise ValueError("holdout has no rows with observed values.")
    frames = [train, synthetic] + ([holdout] if holdout is not None else [])
    nums, cats, ranges = _gower_encode(frames, kinds)
    r = 2 if holdout is not None else 0  # reference rows
    ref_num_nan, ref_cat_nan = np.isnan(nums[r]), cats[r] < 0
    masked = bool(match_missing) and (ref_num_nan.any() or ref_cat_nan.any()) \
        and not (np.isnan(nums[1]).any() or (cats[1] < 0).any())
    if masked:
        # Skipping missing cells makes rows with missing values look closer to
        # the training data, so complete synthetic rows (e.g. all ForestFlow
        # output) are not comparable with incomplete reference rows. Give each
        # synthetic row the missingness pattern of a random reference row, so
        # both sides are compared on equally many columns.
        pick = _make_rng(random_state).integers(0, len(nums[r]), len(nums[1]))
        nums[1][ref_num_nan[pick]] = np.nan
        cats[1][ref_cat_nan[pick]] = -1
    d_syn, i_syn = _nearest(nums[1], cats[1], nums[0], cats[0], ranges)
    # Authenticity (Alaa et al. 2022) needs, for each training record, the
    # distance to its closest *other* training record (both with their own
    # missing cells skipped, like every Gower distance here).
    n_train = len(train)
    if n_train >= 2:
        d_loo, i_loo, d_loo2 = _nearest(nums[0], cats[0], nums[0], cats[0], ranges, exclude_self=True, second=True)
    if holdout is not None:
        d_ref, i_ref = _nearest(nums[2], cats[2], nums[0], cats[0], ranges)
        reference = "holdout"
        ref_loo = d_loo[i_ref] if n_train >= 2 else None
    else:
        d_ref, i_ref = d_loo, i_loo
        reference = "train-loo"
        # Training row i plays a synthetic row of a generator trained without
        # it: its closest record i* = i_loo[i] is compared with the distance
        # from i* to the training data without i and i*.
        ref_loo = (np.where(i_loo[i_loo] == np.arange(n_train), d_loo2[i_loo], d_loo[i_loo])
                   if n_train >= 3 else None)
    return MemorizationReport(d_syn, i_syn, d_ref, reference, near_quantile, masked,
                              nearest_loo_dcr=d_loo[i_syn] if n_train >= 2 else None,
                              reference_nearest_loo_dcr=ref_loo)


def _make_rng(random_state):
    """``numpy.random.Generator`` from None / int / Generator / RandomState."""
    if isinstance(random_state, np.random.RandomState):
        return np.random.default_rng(random_state.randint(np.iinfo(np.int32).max))
    return np.random.default_rng(random_state)


def _resolve_columns(refs, columns, what):
    """Column names for ``refs`` (names or positions of ``columns``)."""
    if refs is None:
        return []
    if isinstance(refs, (str, Integral)) or not np.iterable(refs):
        refs = [refs]
    out = []
    for r in refs:
        if r in columns:
            out.append(r)
        elif isinstance(r, Integral) and 0 <= r < len(columns):
            out.append(columns[r])
        else:
            raise KeyError(f"{what} entry {r!r} is not a column name or position of train.")
    return out


def _column_kind(name, dtype):
    """``"cat"`` (match / mismatch) or ``"num"`` (range-scaled difference) from the dtype.

    Same detection as :class:`tim_utils.forest_flow.ForestFlow`, whose binary
    (bool) columns are compared by match / mismatch too.
    """
    if isinstance(dtype, pd.CategoricalDtype) or pdt.is_bool_dtype(dtype) \
            or pdt.is_object_dtype(dtype) or pdt.is_string_dtype(dtype):
        return "cat"
    if pdt.is_numeric_dtype(dtype):
        return "num"
    raise TypeError(f"Column {name!r} has unsupported dtype {dtype}; convert it to numbers or "
                    "categories first.")
