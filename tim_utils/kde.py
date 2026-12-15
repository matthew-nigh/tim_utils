"""KernelDensity: scikit-learn ``KernelDensity`` with extra bandwidth rules and sampling kernels."""
import itertools
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity as SKLearnKernelDensity
from sklearn.neighbors._ball_tree import BallTree
from sklearn.neighbors._kd_tree import KDTree
from sklearn.neighbors._kde import VALID_KERNELS, VALID_METRICS
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, Real, StrOptions
from sklearn.utils.extmath import row_norms
from sklearn.utils.validation import _check_sample_weight, check_is_fitted

try:  # scikit-learn >= 1.6
    from sklearn.utils.validation import validate_data as _sk_validate_data
except ImportError:  # pragma: no cover - older scikit-learn
    _sk_validate_data = None

__all__ = ["KernelDensity"]

# Fitted data is stored in float64, as in scikit-learn. (It used to be float32,
# which quantised data with large offsets, e.g. timestamps, before both scoring
# and sampling.)
DTYPE = np.float64

NIGH_BANDWIDTH_REPO = "https://github.com/matthew-nigh/nigh-bandwidth"
NIGH_BANDWIDTH_MOVED_MESSAGE = (
    "KernelDensity.nigh_bandwidth() has been removed from tim_utils and moved to "
    f"{NIGH_BANDWIDTH_REPO} for testing. Use it from that repository. "
    "(The bandwidth=\"nigh\" rule of KernelDensity is unaffected.)"
)


def _validate_data(estimator, X, **kwargs):
    """``BaseEstimator._validate_data`` was removed in scikit-learn 1.6."""
    if _sk_validate_data is not None:
        return _sk_validate_data(estimator, X, **kwargs)
    return estimator._validate_data(X, **kwargs)  # pragma: no cover


def _check_non_negative_sample_weight(sample_weight, X, dtype):
    """``only_non_negative`` was renamed ``ensure_non_negative`` in scikit-learn 1.6."""
    try:
        return _check_sample_weight(sample_weight, X, dtype=dtype, ensure_non_negative=True)
    except TypeError:  # pragma: no cover - older scikit-learn
        return _check_sample_weight(sample_weight, X, dtype=dtype, only_non_negative=True)


def _resolve_bandwidth(bandwidth, n_features):
    """Validate a numeric bandwidth.

    Returns ``(bandwidth_, scale)``. ``scale`` is ``None`` for a scalar
    (isotropic) bandwidth, and the float64 array of per-dimension bandwidths,
    shape ``(n_features,)``, for an anisotropic one.
    """
    if isinstance(bandwidth, Real):  # scalars (incl. rule results) unchanged
        return bandwidth, None
    try:
        h = np.asarray(bandwidth, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bandwidth must be a positive number or an array of shape "
            f"({n_features},) of positive numbers, got {bandwidth!r}."
        ) from exc
    if h.ndim == 0:
        scale = None
    elif h.shape == (n_features,):
        scale = h
    else:
        raise ValueError(
            f"A per-dimension bandwidth must have shape ({n_features},) to match "
            f"the {n_features} features of X, got shape {h.shape}."
        )
    if not (np.all(np.isfinite(h)) and np.all(h > 0)):
        raise ValueError(f"All bandwidth values must be finite and > 0, got {h.tolist()}.")
    return (float(h) if scale is None else scale), scale


TREE_DICT = {"ball_tree": BallTree, "kd_tree": KDTree}

class KernelDensity(SKLearnKernelDensity):
    """scikit-learn ``KernelDensity`` with extra bandwidth options and sampling kernels.

    Differences from :class:`sklearn.neighbors.KernelDensity`:

    - ``bandwidth`` may also be ``"nigh"`` (a percentile of nearest-neighbour
      distances, see :meth:`fit`) or an array of shape ``(n_features,)`` giving
      one bandwidth per dimension (an anisotropic kernel). With an array
      bandwidth ``h`` the kernel is ``K(||(x - x_i) / h||) / prod(h)``.
      Internally ``tree_`` is then built on ``X / h`` and evaluated with unit
      bandwidth, and :meth:`score_samples` adds the ``-sum(log(h))``
      change-of-scale term. The rescaling is applied before ``metric`` is
      evaluated. :meth:`sample` draws from the same density.
    - :meth:`sample` supports the gaussian, tophat, linear, exponential and
      epanechnikov kernels.
    - ``fitted_data`` holds the training data (float64, original scale).

    ``nigh_bandwidth()`` has moved to
    https://github.com/matthew-nigh/nigh-bandwidth; calling it raises
    ``NotImplementedError``.

    See :class:`sklearn.neighbors.KernelDensity` for the other parameters.
    """

    _parameter_constraints: dict = {
        "bandwidth": [
            Interval(Real, 0, None, closed="neither"),
            StrOptions({"scott", "silverman", "nigh"}),
            "array-like",
        ],
        "algorithm": [StrOptions(set(TREE_DICT.keys()) | {"auto"})],
        "kernel": [StrOptions(set(VALID_KERNELS))],
        "metric": [
            StrOptions(
                set(itertools.chain(*[VALID_METRICS[alg] for alg in TREE_DICT.keys()]))
            )
        ],
        "atol": [Interval(Real, 0, None, closed="left")],
        "rtol": [Interval(Real, 0, None, closed="left")],
        "breadth_first": ["boolean"],
        "leaf_size": [Interval(Integral, 1, None, closed="left")],
        "metric_params": [None, dict],
    }
    
    def fit(self, X, y=None, sample_weight=None, percent_ignored=1, n_init=25, approach = "full-calculation"):
        """Fit the Kernel Density model on the data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            List of n_features-dimensional data points.  Each row
            corresponds to a single data point.

        y : None or array-like, default=None
            Only used by ``bandwidth="nigh"``: if an array of reference points
            is given, the bandwidth is the ``100 - percent_ignored`` percentile
            of the distances from each point of ``X`` to its nearest reference
            point. Otherwise ignored.

        sample_weight : array-like of shape (n_samples,), default=None
            List of sample weights attached to the data X.

            .. versionadded:: 0.20

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        self._validate_params()

        algorithm = self._choose_algorithm(self.algorithm, self.metric)

        if isinstance(self.bandwidth, str):
            if self.bandwidth == "scott":
                self.bandwidth_ = X.shape[0] ** (-1 / (X.shape[1] + 4))
            elif self.bandwidth == "silverman":
                self.bandwidth_ = (X.shape[0] * (X.shape[1] + 2) / 4) ** (
                    -1 / (X.shape[1] + 4))
            elif self.bandwidth == "nigh":
                if isinstance(y, pd.DataFrame) or isinstance(y, np.ndarray):
                    if isinstance(X, pd.DataFrame):
                        X = X.values
                    if isinstance(y, pd.DataFrame):
                        y = y.values
                    dist = np.linalg.norm(X - y[:, None], axis=-1)
                    self.bandwidth_ = np.percentile(dist.min(0), 100 - percent_ignored)
                elif y == None:
                    if isinstance(X, pd.DataFrame):
                        X_ = X.values
                    else:
                        X_ = X
                    if approach == "cross-validation":
                        bands = np.empty(shape=[1, 0])
                        for i in range(n_init):
                            xtr, xte = train_test_split(X_, train_size=.8, random_state=i)
                            small_chunksize, large_chunksize = 10, 100
                            tr_points = xtr.shape[0]
                            te_points = xte.shape[0]
                            min_dists = np.zeros(te_points)
                            for i in range(0, te_points, large_chunksize):
                                large_chunk = xte[i:i + large_chunksize]
                                large_dist = np.zeros(
                                    shape=[large_chunk.shape[0], int(np.ceil(tr_points / small_chunksize))])
                                for j in range(0, tr_points, small_chunksize):
                                    small_chunk = xtr[j:j + small_chunksize]
                                    small_dist = np.linalg.norm(large_chunk - small_chunk[:, None], axis=-1)
                                    small_dist[small_dist == 0] = np.inf
                                    large_dist[:, j // small_chunksize] = small_dist.min(0)
                                min_dists[i:i + large_chunk.shape[0]] = large_dist.min(1)
                            bands=np.append(bands,np.percentile(min_dists, 100 - percent_ignored))
                        #print(f"median : {np.median(bands)} mean:{np.mean(bands)}")
                        self.bandwidth_ = np.mean(bands)
                    elif approach == "full-calculation":
                        small_chunksize, large_chunksize = 10, 100
                        num_points = X_.shape[0]
                        min_dists = np.zeros(num_points)
                        for i in range(0, num_points, large_chunksize):
                            large_chunk = X_[i:i + large_chunksize]
                            large_dist = np.zeros(
                                shape=[large_chunk.shape[0], int(np.ceil(num_points / small_chunksize))])
                            for j in range(0, num_points, small_chunksize):
                                small_chunk = X_[j:j + small_chunksize]
                                small_dist = np.linalg.norm(large_chunk - small_chunk[:, None], axis=-1)
                                small_dist[small_dist == 0] = np.inf
                                large_dist[:, j // small_chunksize] = small_dist.min(0)
                            min_dists[i:i + large_chunk.shape[0]] = large_dist.min(1)
                        self.bandwidth_ = np.percentile(min_dists, 100-percent_ignored)


        else:
            self.bandwidth_ = self.bandwidth

        X = _validate_data(self, X, order="C", dtype=DTYPE)
        self.fitted_data = X
        # A per-dimension (array) bandwidth h is handled by whitening: the tree
        # is built on X / h and evaluated with unit bandwidth (see score_samples).
        self.bandwidth_, self._bandwidth_scale = _resolve_bandwidth(self.bandwidth_, X.shape[1])

        if sample_weight is not None:
            sample_weight = _check_non_negative_sample_weight(sample_weight, X, DTYPE)

        kwargs = self.metric_params
        if kwargs is None:
            kwargs = {}
        self.tree_ = TREE_DICT[algorithm](
            X if self._bandwidth_scale is None else X / self._bandwidth_scale,
            metric=self.metric,
            leaf_size=self.leaf_size,
            sample_weight=sample_weight,
            **kwargs,
        )
        return self

    def nigh_bandwidth(self, *args, **kwargs):
        """Removed: moved to https://github.com/matthew-nigh/nigh-bandwidth for testing.

        Always raises :class:`NotImplementedError` with a message pointing to
        that repository. The ``bandwidth="nigh"`` rule is unaffected.
        """
        raise NotImplementedError(NIGH_BANDWIDTH_MOVED_MESSAGE)

    def score_samples(self, X):
        """Compute the log-likelihood of each sample under the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            An array of points to query.  Last dimension should match dimension
            of training data (n_features).

        Returns
        -------
        density : ndarray of shape (n_samples,)
            Log-likelihood of each sample in `X`. These are normalized to be
            probability densities, so values will be low for high-dimensional
            data. With a per-dimension bandwidth ``h`` this is the density of
            the anisotropic kernel, ``K(||(x - x_i) / h||) / prod(h)``, i.e. the
            density that :meth:`sample` draws from.
        """
        check_is_fitted(self)
        scale = getattr(self, "_bandwidth_scale", None)
        if scale is None:
            return super().score_samples(X)

        X = _validate_data(self, X, order="C", dtype=DTYPE, reset=False)
        if self.tree_.sample_weight is None:
            N = self.tree_.data.shape[0]
        else:
            N = self.tree_.sum_weight
        # Densities in the whitened space are prod(h) times larger, so scale
        # atol the same way to keep it in the units of the original data.
        log_det = np.log(scale).sum()
        log_density = self.tree_.kernel_density(
            X / scale,
            h=1.0,
            kernel=self.kernel,
            atol=self.atol * N * np.prod(scale),
            rtol=self.rtol,
            breadth_first=self.breadth_first,
            return_log=True,
        )
        return log_density - np.log(N) - log_det

    def sample(self, n_samples=1, random_state=None):
        """Generate random samples from the model.

        Implemented for the gaussian, tophat, linear, exponential and
        epanechnikov kernels. A per-dimension bandwidth scales each dimension
        of the kernel separately.

        Parameters
        ----------
        n_samples : int, default=1
            Number of samples to generate.

        random_state : int, RandomState instance or None, default=None
            Determines random number generation used to generate
            random samples. Pass an int for reproducible results
            across multiple function calls.
            See :term:`Glossary <random_state>`.

        Returns
        -------
        X : array-like of shape (n_samples, n_features)
            List of samples.
        """
        check_is_fitted(self)
        # TODO: implement sampling for other valid kernel shapes
        if self.kernel not in {"gaussian", "tophat", "linear", "exponential", "epanechnikov"}:
            raise NotImplementedError()

        if getattr(self, "_bandwidth_scale", None) is None:
            data = np.asarray(self.tree_.data)
        else:  # tree_ holds the whitened data; draw around the original points
            data = np.asarray(self.fitted_data)

        rng = check_random_state(random_state)
        u = rng.uniform(0, 1, size=n_samples)
        if self.tree_.sample_weight is None:
            i = (u * data.shape[0]).astype(np.int64)
        else:
            cumsum_weight = np.cumsum(np.asarray(self.tree_.sample_weight))
            sum_weight = cumsum_weight[-1]
            i = np.searchsorted(cumsum_weight, u * sum_weight)
        if self.kernel == "gaussian":
            return np.atleast_2d(rng.normal(data[i], self.bandwidth_))
        # Use a local array instead of overwriting ``self.bandwidth_`` (which
        # previously turned a scalar bandwidth into an array after the first
        # call and broke later ``score_samples`` calls).
        bandwidth = np.atleast_1d(np.asarray(self.bandwidth_, dtype=float))

        dim = data.shape[1]
        X = rng.normal(size=(n_samples, dim))
        X /= row_norms(X, squared=False)[:, None]
        if self.kernel == "tophat":
            rads = rng.uniform(size=(n_samples)) ** (1 / dim)
        elif self.kernel == "linear":
            rads = rng.beta(a=dim, b=2, size=(n_samples))
        elif self.kernel == "epanechnikov":
            rads = np.sqrt(rng.beta(a=dim / 2, b=2, size=(n_samples)))
        elif self.kernel == "exponential":
            rads = rng.gamma(dim, size=(n_samples))
        X *= rads[:, None]
        X = X * bandwidth[None, :]
        return np.atleast_2d(data[i] + X)
    
