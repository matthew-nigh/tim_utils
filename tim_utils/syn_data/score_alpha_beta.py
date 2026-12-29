"""Score-based alpha-precision and beta-recall (no embedding, no torch).

This module computes the alpha-precision and beta-recall curves of Alaa et al.
(ICML 2022, "How Faithful is your Synthetic Data?") without training a
one-class embedding. Each support is described by an "outlyingness" score
fitted on that distribution alone, and the alpha- (or beta-) support is the set
of points whose score is at most the alpha- (or beta-) quantile of the scores
of the distribution's own points.

Definitions
-----------
For a "support" sample A and a "query" sample B, ``score_support(A, B)`` fits a
score model s_A on A only and returns

    support scores  s_A(a_i)  for every row a_i of A, scored leave-one-out
                    (or out-of-sample in the same sense) where the estimator
                    allows it, so that A's own points are on the same footing
                    as fresh points;
    query scores    s_A(b_j)  for every row b_j of B, under the fit on all of A.

The support coverage curve at level q is

    C(q) = mean_j [ s_A(b_j) <= quantile_q( s_A(a_1), ..., s_A(a_n) ) ].

Then, with real data X and synthetic data Y,

    alpha-precision curve  P(alpha) = C(alpha) with A = X (real), B = Y (synthetic)
    beta-recall curve      R(beta)  = C(beta)  with A = Y (synthetic), B = X (real)

i.e. P(alpha) is the fraction of synthetic rows inside the alpha-support of the
real distribution, and R(beta) is the fraction of real rows inside the
beta-support of the synthetic distribution (the paper's Eq. 4 and Eq. 5). The
two directions use exactly the same procedure with the roles swapped, so

    alpha_precision(real=X, synthetic=Y) == beta_recall(real=Y, synthetic=X)

holds exactly (up to the GMM's seeded fit, which is also made order- and
role-independent).

Integrated scores follow the existing tim_utils files (``new_alpha_beta.py``,
``alpha_beta_prec_recall.py``): on the grid ``alphas = linspace(0, 1, n_steps)``,

    Delta = 1 - 2 * sum_k |alphas[k] - curve[k]| * (alphas[1] - alphas[0]).

Delta is 1 for a curve on the diagonal and penalizes deviations in either
direction: a synthetic sample that is too narrow lowers both alpha-precision
(its points crowd the center of the real support, so P(alpha) > alpha) and
beta-recall (real points fall outside the narrow synthetic support, so
R(beta) < beta); a sample that is too wide or shifted mainly lowers
alpha-precision and, by the symmetry, a too-wide sample also has R(beta) > beta.

Standardization
---------------
Each direction standardizes with the statistics of ITS SUPPORT sample: real
mean and standard deviation for alpha-precision, synthetic mean and standard
deviation for beta-recall. The support estimate of a distribution therefore
depends on that distribution's sample only (as the definition requires), and
the alpha/beta symmetry above holds. The choice matters because the
Ledoit-Wolf target, the KDE's isotropic kernel and the GMM's ``reg_covar`` are
not invariant to per-feature rescaling.

Constant columns: a column that is constant in the support sample cannot be
standardized. It is removed from the score model and, with
``constant_columns="strict"`` (default), any query row whose value in such a
column differs from the constant (``np.isclose`` with ``rtol = atol =
const_tol``) gets score +inf, i.e. lies outside every level set of that
support. This is what the definition implies: a distribution that is constant
in a feature has no support away from that value. With
``constant_columns="ignore"`` those columns are simply dropped for that
direction. A support sample that is constant in every column (for example a
fully collapsed synthetic sample) gives all-zero support scores; query rows
then count as inside only if they match it exactly.

Estimators
----------
``"mahalanobis"`` (default; recommended in general)
    Mahalanobis distance under the Ledoit-Wolf shrinkage covariance
    (scikit-learn's ``LedoitWolf``: target (trace / d) * I on the standardized
    data) around the support mean. Each support point is scored leave-one-out:
    the mean, covariance and Ledoit-Wolf intensity are refitted without it.
    The leave-one-out fits are computed in closed form (rank-one downdates of
    the moment sums), vectorized in chunks: cost O(n * d^3), no Python loop
    over n. This is the follow-up experiment's SHRINK-LW-LOO estimator. It
    matched the oracle on every unimodal Gaussian benchmark up to d = 32 even
    at n = 100. It describes one elliptical support, so it cannot see
    multimodality or a sample collapsed onto a few points spread over the
    support (see Caveats).

``"gmm"`` (for LOW-DIMENSIONAL MULTIMODAL data)
    Score = minus the log density of a Gaussian mixture with full covariances
    and ``reg_covar`` (default 1e-3), the number of components K = 1..k_max
    chosen by BIC, ``n_init`` restarts, seeded with ``random_state``. Support
    points are scored IN-SAMPLE (no leave-one-out; n refits would be costly),
    as in the follow-up's GMM-BIC. This in-sample bias is small when n is
    large compared with the number of mixture parameters, but grows with d;
    the follow-up found GMM-BIC degrades at small n and high d (for example
    d = 32, n = 100). Rows are sorted before fitting, so the result does not
    depend on row order. Use it when d is small (about 4 or less) and the data
    are clearly multimodal.

``"kde"`` (for LOW-DIMENSIONAL MULTIMODAL data)
    Score = minus the log density of a Gaussian-kernel KDE with an isotropic
    kernel on the standardized data and Scott bandwidth h = n^(-1/(d+4)).
    Support points are scored leave-one-out (self term dropped, normalized by
    n - 1). WARNING: at about 8 or more dimensions KDE level sets behave badly.
    Under leave-one-out an exact copy of a support point has more density
    than any support point has, so a synthetic sample that memorizes the real
    rows gets alpha-precision near 0 (the oracle gives about 1); without
    leave-one-out even good samples score about 0. The same artifact applies
    to beta-recall when the synthetic sample contains duplicated rows. A
    warning is issued when d >= 8.

Beta-coverage (optional, NOT beta-recall)
-----------------------------------------
The existing tim_utils files return a curve they call beta, which is a
beta-COVERAGE: a real point x_i counts at level beta when (1) its nearest
synthetic point y* is closer to it than its nearest other real point, and
(2) y* lies inside the beta-quantile of the "distance to center" of the
nearest-synthetic points. For comparison this module can report the same
construction with the synthetic-model score (the leave-one-out synthetic
scores used for beta-recall) in place of the embedding distance to the
center, and with nearest-neighbor distances measured on data standardized
with real statistics. It is labeled ``beta_coverage_curve`` /
``Delta_coverage_beta``. It is a local, nearest-neighbor coverage statistic,
not the paper's beta-recall, and it is not symmetric. Off by default
(``beta_coverage=True`` to request it). Note that condition (1) alone holds
for only about half of the real points when the synthetic sample is a fresh
draw from the real distribution of the same size, so the curve tops out near
0.5 and Delta_coverage_beta is about 0.45-0.5 even for a perfect generator
(the Dec 28 review saw the same 0.19-0.51 range for the existing files).

Caveats
-------
* Scores are global summaries of a support. The Mahalanobis estimator sees a
  synthetic sample collapsed onto a few points spread across the real
  support as having about the right covariance, so beta-recall (and
  alpha-precision) barely penalize it; the beta-coverage or a density
  estimator in low dimension are better at that.
* The Mahalanobis estimator penalizes small independent noise along
  near-collinear real directions (breast-cancer good-sample alpha-precision
  0.80 in the follow-up against 0.94 for a plain distance to the mean).
  Whether that is wanted is a judgment call.
* At least 3 rows are required in each sample (leave-one-out needs n - 1 >= 2).
  Small samples give noisy quantiles and curves. Beta-recall fits a model on
  the synthetic sample, so it needs a synthetic sample large enough to
  describe a support: with only a few synthetic rows (say fewer than a few
  times d) Ledoit-Wolf shrinks almost to a sphere, a full-covariance GMM is
  nearly singular, and the beta-quantiles come from a handful of scores, so
  the estimators can disagree widely (5 rows in d = 10: Mahalanobis 0.93,
  GMM -0.03). Do not read much into beta-recall in that regime.

Public API
----------
``compute_score_alpha_beta(real, synthetic, estimator="mahalanobis", ...)``
    -> ``ScoreAlphaBetaResult`` (curves, Delta scores and per-point scores).
``alpha_precision(real, synthetic, ...)`` / ``beta_recall(real, synthetic, ...)``
    -> ``(alphas, curve, Delta)`` for one direction only.
``score_support(support, query, ...)``
    -> ``SupportScores`` (the shared primitive).
``integrated_delta(levels, curve)``
    -> the Delta formula above.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

__all__ = [
    "ESTIMATORS",
    "ScoreAlphaBetaResult",
    "SupportScores",
    "alpha_precision",
    "beta_recall",
    "compute_score_alpha_beta",
    "integrated_delta",
    "score_support",
]

ESTIMATORS = ("mahalanobis", "gmm", "kde")
MIN_ROWS = 3
KDE_WARN_DIM = 8
# Elements per temporary array when vectorizing (about 32 MB of float64).
_CHUNK_ELEMS = 4_000_000


# --------------------------------------------------------------------------- results


@dataclass
class SupportScores:
    """Output of :func:`score_support`.

    Attributes:
        support_scores: (n_support,) score of each support row under the model
            fitted on the support sample (leave-one-out for "mahalanobis" and
            "kde", in-sample for "gmm"). Higher = more outlying.
        query_scores: (n_query,) score of each query row under the model fitted
            on all support rows; +inf for rows that break a constant support
            column (``constant_columns="strict"``).
        info: fitted settings, e.g. ``estimator``, ``shrinkage`` (Ledoit-Wolf
            intensity of the full fit), ``n_components`` (GMM K), ``bandwidth``
            (KDE h), ``constant_columns`` (indices), ``n_features_used``,
            ``n_query_outside_constant``.
    """

    support_scores: np.ndarray
    query_scores: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoreAlphaBetaResult:
    """Output of :func:`compute_score_alpha_beta`.

    Curves are evaluated on ``alphas`` (the same grid is used for alpha and
    beta levels). Delta scores use :func:`integrated_delta`; 1 is best.

    Attributes:
        alphas: (n_steps,) levels ``linspace(0, 1, n_steps)``.
        alpha_precision_curve: fraction of synthetic rows inside the
            alpha-support of the real data, per level.
        beta_recall_curve: fraction of real rows inside the beta-support of the
            synthetic data, per level (the paper's beta-recall).
        Delta_precision_alpha: integrated alpha-precision.
        Delta_recall_beta: integrated beta-recall.
        beta_coverage_curve: optional nearest-neighbor beta-COVERAGE curve
            (the construction the existing files call beta; not beta-recall),
            or None if not requested.
        Delta_coverage_beta: integrated beta-coverage, or None.
        real_scores_real_model: (n_real,) real rows under the real model
            (leave-one-out where applicable).
        synthetic_scores_real_model: (n_synthetic,) synthetic rows under the
            real model.
        synthetic_scores_synthetic_model: (n_synthetic,) synthetic rows under
            the synthetic model (leave-one-out where applicable).
        real_scores_synthetic_model: (n_real,) real rows under the synthetic
            model.
        info: ``{"estimator", "n_steps", "alpha": {...}, "beta": {...}}`` with
            the per-direction fit details from :class:`SupportScores`.
    """

    alphas: np.ndarray
    alpha_precision_curve: np.ndarray
    beta_recall_curve: np.ndarray
    Delta_precision_alpha: float
    Delta_recall_beta: float
    beta_coverage_curve: Optional[np.ndarray]
    Delta_coverage_beta: Optional[float]
    real_scores_real_model: np.ndarray
    synthetic_scores_real_model: np.ndarray
    synthetic_scores_synthetic_model: np.ndarray
    real_scores_synthetic_model: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return the fields as a plain dict."""
        return asdict(self)


# --------------------------------------------------------------------------- validation


def _to_array(name: str, data) -> Tuple[np.ndarray, Optional[list]]:
    columns = None
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):  # pandas DataFrame
        columns = list(data.columns)
        try:
            arr = data.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: all columns must be numeric ({exc})") from exc
    else:
        try:
            arr = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: could not convert to a float array ({exc})") from exc
    if arr.ndim == 1:
        raise ValueError(
            f"{name}: expected a 2-D array (n_rows, n_features); got 1-D. "
            "Use x.reshape(-1, 1) for a single feature."
        )
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected a 2-D array, got shape {arr.shape}")
    if arr.shape[1] < 1:
        raise ValueError(f"{name}: needs at least one column")
    if arr.shape[0] < MIN_ROWS:
        raise ValueError(f"{name}: needs at least {MIN_ROWS} rows, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains NaN or infinite values")
    return arr, columns


def _validate_pair(a, b, name_a: str, name_b: str) -> Tuple[np.ndarray, np.ndarray]:
    A, ca = _to_array(name_a, a)
    B, cb = _to_array(name_b, b)
    if A.shape[1] != B.shape[1]:
        raise ValueError(
            f"{name_a} has {A.shape[1]} columns but {name_b} has {B.shape[1]}"
        )
    if ca is not None and cb is not None and ca != cb:
        if set(ca) != set(cb) or len(set(ca)) != len(ca):
            raise ValueError(f"{name_a} and {name_b} have different column names")
        pos = {c: i for i, c in enumerate(cb)}
        B = B[:, [pos[c] for c in ca]]  # align by name
    return A, B


def _check_estimator(estimator: str) -> str:
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    return estimator


def _levels(n_steps: int) -> np.ndarray:
    if int(n_steps) != n_steps or n_steps < 2:
        raise ValueError("n_steps must be an integer >= 2")
    return np.linspace(0.0, 1.0, int(n_steps))


# --------------------------------------------------------------------------- estimators


def _solve_quadratic(cov: np.ndarray, diff: np.ndarray) -> np.ndarray:
    """diff' cov^-1 diff for a stack: cov (c, d, d), diff (c, d)."""
    try:
        sol = np.linalg.solve(cov, diff[..., None])[..., 0]
    except np.linalg.LinAlgError:
        sol = np.einsum("cij,cj->ci", np.linalg.pinv(cov), diff)
    return np.einsum("ci,ci->c", diff, sol)


def _lw_mahalanobis_loo(Z: np.ndarray) -> np.ndarray:
    """Leave-one-out Ledoit-Wolf Mahalanobis distance of every row of Z.

    For row i: mean m_i, empirical covariance S_i (divisor n - 1, matching
    scikit-learn's biased estimator on the remaining n - 1 rows) and the
    Ledoit-Wolf intensity s_i are those of Z without row i; the distance is
    sqrt((z_i - m_i)' C_i^-1 (z_i - m_i)) with C_i = (1 - s_i) S_i +
    s_i (trace(S_i) / d) I. All quantities come from rank-one downdates of
    full-sample moment sums, so the result equals refitting
    ``sklearn.covariance.LedoitWolf`` n times (up to rounding).

    Shrinkage formula (scikit-learn's ``ledoit_wolf_shrinkage`` on centered
    data Y with n rows): with S = Y'Y / n,
        b = (sum_k ||y_k||^4 / n - ||S||_F^2) / (d * n)
        delta = (||S||_F^2 - trace(S)^2 / d) / d
        s = min(b, delta) / delta   (0 if that is 0).
    """
    n, d = Z.shape
    n1 = n - 1
    q = np.einsum("ij,ij->i", Z, Z)
    s1 = Z.sum(0)
    Qs = q.sum()
    A4 = np.dot(q, q)
    M2 = Z.T @ Z
    v = Z.T @ q
    out = np.empty(n)
    eye = np.eye(d)
    chunk = max(1, _CHUNK_ELEMS // max(1, 2 * d * d))
    for start in range(0, n, chunk):
        x = Z[start:start + chunk]
        qi = q[start:start + chunk]
        m = (s1 - x) / n1                                    # (c, d)
        M2i = M2[None] - x[:, :, None] * x[:, None, :]       # (c, d, d)
        S = M2i / n1 - m[:, :, None] * m[:, None, :]
        tr = (Qs - qi) / n1 - np.einsum("ci,ci->c", m, m)
        fro2 = np.einsum("cij,cij->c", S, S)
        cc = np.einsum("ci,ci->c", m, m)
        # sum_{k != i} ||z_k - m||^4, expanded with ||z - m||^2 = q - 2 z.m + ||m||^2
        b4 = (
            (A4 - qi * qi)
            + 4.0 * np.einsum("ci,cij,cj->c", m, M2i, m)
            + n1 * cc * cc
            - 4.0 * np.einsum("ci,ci->c", v[None] - qi[:, None] * x, m)
            + 2.0 * cc * (Qs - qi)
            - 4.0 * cc * np.einsum("ci,ci->c", s1[None] - x, m)
        )
        if d == 1:
            shrink = np.zeros(len(x))
        else:
            b = (b4 / n1 - fro2) / (d * n1)
            delta = (fro2 - tr * tr / d) / d
            b = np.clip(np.minimum(b, delta), 0.0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                shrink = np.where(delta > 0, b / delta, 0.0)
            shrink = np.clip(shrink, 0.0, 1.0)
        C = (1.0 - shrink)[:, None, None] * S + (shrink * tr / d)[:, None, None] * eye
        out[start:start + chunk] = _solve_quadratic(C, x - m)
    return np.sqrt(np.maximum(out, 0.0))


def _mahalanobis_scores(Zs: np.ndarray, Zq: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    lw = LedoitWolf().fit(Zs)
    diff = Zq - lw.location_
    try:
        sol = np.linalg.solve(lw.covariance_, diff.T).T
    except np.linalg.LinAlgError:
        sol = diff @ np.linalg.pinv(lw.covariance_)
    sq = np.sqrt(np.maximum(np.einsum("ij,ij->i", diff, sol), 0.0))
    ss = _lw_mahalanobis_loo(Zs)
    return ss, sq, {"shrinkage": float(lw.shrinkage_)}


def _kde_neg_log_density(Zs: np.ndarray, Zq: np.ndarray, h: float, loo: bool) -> np.ndarray:
    """-log density of an isotropic Gaussian KDE (centers Zs, bandwidth h) at Zq.

    loo=True requires Zq is Zs: the self term is dropped and the sum is
    normalized by n - 1.
    """
    n, d = Zs.shape
    norm = np.log(n - 1 if loo else n) + d * np.log(h) + 0.5 * d * np.log(2.0 * np.pi)
    sq_s = np.einsum("ij,ij->i", Zs, Zs)
    out = np.empty(len(Zq))
    chunk = max(1, _CHUNK_ELEMS // n)
    for start in range(0, len(Zq), chunk):
        Q = Zq[start:start + chunk]
        D = np.einsum("ij,ij->i", Q, Q)[:, None] + sq_s[None, :] - 2.0 * Q @ Zs.T
        K = -np.maximum(D, 0.0) / (2.0 * h * h)
        if loo:
            rows = np.arange(len(Q))
            K[rows, start + rows] = -np.inf
        out[start:start + chunk] = -(logsumexp(K, axis=1) - norm)
    return out


def _kde_scores(Zs: np.ndarray, Zq: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    n, d = Zs.shape
    if d >= KDE_WARN_DIM:
        warnings.warn(
            f"estimator='kde' with {d} dimensions: KDE level sets behave badly at about "
            f"{KDE_WARN_DIM} or more dimensions (memorized copies score near 0). "
            "Prefer estimator='mahalanobis'.",
            UserWarning,
            stacklevel=4,
        )
    h = float(n ** (-1.0 / (d + 4)))  # Scott, on standardized data
    ss = _kde_neg_log_density(Zs, Zs, h, loo=True)
    sq = _kde_neg_log_density(Zs, Zq, h, loo=False)
    return ss, sq, {"bandwidth": h}


def _gmm_scores(
    Zs: np.ndarray, Zq: np.ndarray, k_max: int, reg_covar: float, n_init: int, random_state
) -> Tuple[np.ndarray, np.ndarray, dict]:
    if int(k_max) != k_max or k_max < 1:
        raise ValueError("k_max must be an integer >= 1")
    # Canonical row order: the fit (k-means init) then does not depend on row order.
    order = np.lexsort(Zs.T[::-1])
    Zfit = Zs[order]
    best = None
    bics = {}
    for K in range(1, min(int(k_max), len(Zs)) + 1):
        try:
            g = GaussianMixture(
                n_components=K,
                covariance_type="full",
                reg_covar=reg_covar,
                n_init=n_init,
                random_state=random_state,
            ).fit(Zfit)
        except (ValueError, np.linalg.LinAlgError):
            continue
        bic = float(g.bic(Zfit))
        bics[K] = bic
        if best is None or bic < best[0]:
            best = (bic, g, K)
    if best is None:
        raise RuntimeError("GaussianMixture failed for every K")
    g = best[1]
    return -g.score_samples(Zs), -g.score_samples(Zq), {"n_components": best[2], "bic": bics}


# --------------------------------------------------------------------------- primitive


def _score_arrays(
    S: np.ndarray,
    Q: np.ndarray,
    estimator: str,
    k_max: int,
    reg_covar: float,
    n_init: int,
    random_state,
    constant_columns: str,
    const_tol: float,
) -> SupportScores:
    if constant_columns not in ("strict", "ignore"):
        raise ValueError("constant_columns must be 'strict' or 'ignore'")
    mean = S.mean(0)
    sd = S.std(0)
    const = (sd == 0) | (sd <= 1e-12 * np.abs(mean))
    keep = ~const
    info: Dict[str, Any] = {
        "estimator": estimator,
        "constant_columns": np.flatnonzero(const).tolist(),
        "n_features_used": int(keep.sum()),
    }
    if keep.any():
        Zs = (S[:, keep] - mean[keep]) / sd[keep]
        Zq = (Q[:, keep] - mean[keep]) / sd[keep]
        if estimator == "mahalanobis":
            ss, sq, extra = _mahalanobis_scores(Zs, Zq)
        elif estimator == "kde":
            ss, sq, extra = _kde_scores(Zs, Zq)
        else:
            ss, sq, extra = _gmm_scores(Zs, Zq, k_max, reg_covar, n_init, random_state)
        info.update(extra)
    else:
        ss, sq = np.zeros(len(S)), np.zeros(len(Q))
    sq = np.array(sq, dtype=np.float64)
    if const.any() and constant_columns == "strict":
        ok = np.isclose(Q[:, const], mean[const][None, :], rtol=const_tol, atol=const_tol)
        outside = ~np.all(ok, axis=1)
        sq[outside] = np.inf
        info["n_query_outside_constant"] = int(outside.sum())
    else:
        info["n_query_outside_constant"] = 0
    return SupportScores(np.asarray(ss, dtype=np.float64), sq, info)


def score_support(
    support,
    query,
    estimator: str = "mahalanobis",
    *,
    k_max: int = 4,
    reg_covar: float = 1e-3,
    n_init: int = 3,
    random_state=0,
    constant_columns: str = "strict",
    const_tol: float = 1e-8,
) -> SupportScores:
    """Fit a score model on ``support`` and score the support and query rows.

    The data are standardized with the support sample's mean and standard
    deviation first. See the module docstring for the estimators and the
    constant-column rule. ``random_state`` seeds the GMM (ignored otherwise).

    Returns:
        :class:`SupportScores`.
    """
    _check_estimator(estimator)
    S, Q = _validate_pair(support, query, "support", "query")
    return _score_arrays(S, Q, estimator, k_max, reg_covar, n_init, random_state,
                         constant_columns, const_tol)


def _coverage_curve(support_scores: np.ndarray, query_scores: np.ndarray,
                    levels: np.ndarray) -> np.ndarray:
    radii = np.quantile(support_scores, levels)
    return (query_scores[:, None] <= radii[None, :]).mean(axis=0)


def integrated_delta(levels, curve) -> float:
    """Delta = 1 - 2 * sum |levels - curve| * (levels[1] - levels[0]).

    The same Riemann-sum formula as ``Delta_precision_alpha`` in the existing
    tim_utils files; expects a uniform grid of levels.
    """
    levels = np.asarray(levels, dtype=np.float64)
    curve = np.asarray(curve, dtype=np.float64)
    return float(1.0 - 2.0 * np.sum(np.abs(levels - curve)) * (levels[1] - levels[0]))


def _beta_coverage_curve(X: np.ndarray, Y: np.ndarray, syn_scores: np.ndarray,
                         levels: np.ndarray) -> np.ndarray:
    """Nearest-neighbor beta-coverage (see module docstring); not beta-recall."""
    m = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs, Ys = (X - m) / sd, (Y - m) / sd
    real_to_real = NearestNeighbors(n_neighbors=2).fit(Xs).kneighbors(Xs)[0][:, 1]
    d_rs, idx = NearestNeighbors(n_neighbors=1).fit(Ys).kneighbors(Xs)
    d_rs, idx = d_rs[:, 0], idx[:, 0]
    near_scores = syn_scores[idx]
    radii = np.quantile(near_scores, levels)
    local = d_rs <= real_to_real
    return (local[:, None] & (near_scores[:, None] <= radii[None, :])).mean(axis=0)


# --------------------------------------------------------------------------- public API


def compute_score_alpha_beta(
    real,
    synthetic,
    estimator: str = "mahalanobis",
    *,
    n_steps: int = 30,
    beta_coverage: bool = False,
    k_max: int = 4,
    reg_covar: float = 1e-3,
    n_init: int = 3,
    random_state=0,
    constant_columns: str = "strict",
    const_tol: float = 1e-8,
) -> ScoreAlphaBetaResult:
    """Score-based alpha-precision and beta-recall (plus optional beta-coverage).

    Args:
        real: (n_real, d) array or DataFrame of real rows.
        synthetic: (n_synthetic, d) array or DataFrame of synthetic rows. If
            both are DataFrames, synthetic columns are aligned to real's by
            name.
        estimator: "mahalanobis" (default; Ledoit-Wolf, leave-one-out), "gmm"
            or "kde" (both for low-dimensional multimodal data; KDE is
            unreliable at about 8 or more dimensions).
        n_steps: number of levels in ``linspace(0, 1, n_steps)`` (30 as in the
            existing tim_utils files).
        beta_coverage: also compute the nearest-neighbor beta-COVERAGE curve
            (the construction the existing files call beta; off by default,
            see the module docstring: about 0.5 for a perfect generator).
        k_max, reg_covar, n_init, random_state: GMM settings (BIC over
            K = 1..k_max, full covariance). ``random_state`` makes it
            deterministic.
        constant_columns, const_tol: handling of columns constant in a support
            sample; see the module docstring.

    Returns:
        :class:`ScoreAlphaBetaResult`.
    """
    _check_estimator(estimator)
    levels = _levels(n_steps)
    X, Y = _validate_pair(real, synthetic, "real", "synthetic")
    kw = dict(estimator=estimator, k_max=k_max, reg_covar=reg_covar, n_init=n_init,
              random_state=random_state, constant_columns=constant_columns,
              const_tol=const_tol)
    a = _score_arrays(X, Y, **kw)   # support = real: alpha-precision
    b = _score_arrays(Y, X, **kw)   # support = synthetic: beta-recall
    pa = _coverage_curve(a.support_scores, a.query_scores, levels)
    rb = _coverage_curve(b.support_scores, b.query_scores, levels)
    cov = dcov = None
    if beta_coverage:
        cov = _beta_coverage_curve(X, Y, b.support_scores, levels)
        dcov = integrated_delta(levels, cov)
    return ScoreAlphaBetaResult(
        alphas=levels,
        alpha_precision_curve=pa,
        beta_recall_curve=rb,
        Delta_precision_alpha=integrated_delta(levels, pa),
        Delta_recall_beta=integrated_delta(levels, rb),
        beta_coverage_curve=cov,
        Delta_coverage_beta=dcov,
        real_scores_real_model=a.support_scores,
        synthetic_scores_real_model=a.query_scores,
        synthetic_scores_synthetic_model=b.support_scores,
        real_scores_synthetic_model=b.query_scores,
        info={"estimator": estimator, "n_steps": int(n_steps), "alpha": a.info, "beta": b.info},
    )


def alpha_precision(real, synthetic, estimator: str = "mahalanobis", *, n_steps: int = 30,
                    **kwargs) -> Tuple[np.ndarray, np.ndarray, float]:
    """Alpha-precision only: returns ``(alphas, curve, Delta_precision_alpha)``.

    Keyword arguments are those of :func:`score_support`.
    """
    levels = _levels(n_steps)
    s = score_support(real, synthetic, estimator, **kwargs)
    curve = _coverage_curve(s.support_scores, s.query_scores, levels)
    return levels, curve, integrated_delta(levels, curve)


def beta_recall(real, synthetic, estimator: str = "mahalanobis", *, n_steps: int = 30,
                **kwargs) -> Tuple[np.ndarray, np.ndarray, float]:
    """Beta-recall only: returns ``(betas, curve, Delta_recall_beta)``.

    The model is fitted on ``synthetic`` (standardized with synthetic
    statistics, synthetic rows scored leave-one-out where applicable) and the
    real rows are scored with it. Keyword arguments are those of
    :func:`score_support`.
    """
    levels = _levels(n_steps)
    s = score_support(synthetic, real, estimator, **kwargs)
    curve = _coverage_curve(s.support_scores, s.query_scores, levels)
    return levels, curve, integrated_delta(levels, curve)
