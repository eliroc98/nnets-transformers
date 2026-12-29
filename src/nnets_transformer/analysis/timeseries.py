"""CPU-only time-series helpers for longitudinal (training-step) trajectories.

Training-step series are non-stationary (trend) and irregularly sampled, so correlating
levels is spurious: both series rise together only because training progresses. We therefore
prewhiten (first-difference or AR(1) residual) before cross-correlating, and judge significance
against an autocorrelation-adjusted effective sample size rather than the raw step count.

`ruptures` and `hmmlearn` are imported lazily so the core package installs without them.
"""
import numpy as np


def _asarray(series):
    return np.asarray(series, dtype=float)


def lag1_autocorr(series):
    """Lag-1 autocorrelation of a (NaN-tolerant) series; 0 for near-constant input."""
    x = _asarray(series)
    x = x[~np.isnan(x)]
    if x.size < 3:
        return 0.0
    x = x - x.mean()
    denom = float(np.dot(x, x))
    return float(np.dot(x[:-1], x[1:]) / denom) if denom else 0.0


def effective_n(series):
    """Autocorrelation-adjusted sample size n_eff = n * (1-r1)/(1+r1), floored at 2."""
    x = _asarray(series)
    n = int(np.sum(~np.isnan(x)))
    if n < 3:
        return float(n)
    r1 = lag1_autocorr(x)
    factor = (1 - r1) / (1 + r1) if r1 > -1 else 1.0
    return float(max(2.0, n * factor))


def prewhiten(series, method="difference"):
    """Strip trend/autocorrelation before correlating.

    'difference' -> first difference (default), 'ar1' -> AR(1) residual, 'none' -> levels.
    """
    x = _asarray(series)
    if method == "none":
        return x
    if method == "difference":
        return np.diff(x)
    if method == "ar1":
        phi = lag1_autocorr(x)
        return x[1:] - phi * x[:-1]
    raise ValueError(f"Unknown prewhiten method: {method}")


def _standardize(x):
    """Z-score, treating floating-point-noise-level variation as constant.

    A near-frozen metric has an SD of ~1e-18 (rounding noise); dividing by it would rescale that
    noise to unit variance and smuggle it into a regression as a spurious predictor. We therefore
    require the SD to exceed a relative floor before standardizing, else return a constant (zero).
    """
    x = x[~np.isnan(x)]
    mean, sd = float(x.mean()), float(x.std())
    if sd <= 1e-9 * (abs(mean) + 1.0):
        return np.zeros_like(x)
    return (x - mean) / sd


def is_constant(series, method="difference"):
    """True when the prewhitened series has no variation — the test standardized_ols applies.

    A constant series standardizes to zeros, so its cross-correlation with anything reads as an
    exact 0; callers use this to report "undefined" instead of a misleading zero."""
    x = prewhiten(series, method)
    x = x[~np.isnan(x)]
    return x.size == 0 or not _standardize(x).any()


def _independent_columns(matrix, tol=0.02):
    """Indices of a maximal well-conditioned column subset (greedy, order-preserving).

    A column is kept only if, after removing its projection onto the already-kept columns, more than
    a fraction `tol` of its norm remains — i.e. it contributes a genuinely new direction. Constant
    (zero) columns and near-duplicates that are collinear by construction (density ≈ edges/const,
    in-strength ≡ out-strength, pagerank ∝ 1/N ∝ active-nodes) are dropped as aliased, so the fit
    stays full-rank and finite instead of producing huge cancelling coefficients.
    """
    kept, basis = [], []
    for j in range(matrix.shape[1]):
        v = matrix[:, j].astype(float).copy()
        norm0 = float(np.linalg.norm(v))
        if norm0 == 0:
            continue
        for b in basis:
            v = v - (v @ b) * b
        if float(np.linalg.norm(v)) > tol * norm0:
            basis.append(v / np.linalg.norm(v))
            kept.append(j)
    return kept


def cross_correlation(x, y, max_lag=5, method="difference"):
    """Standardized cross-correlation of two prewhitened trajectories across lags.

    Positive lag k means x *leads* y (x[t] co-moves with y[t+k]); negative k means y leads x.
    Returns lags/values plus the ~95% noise band, the contemporaneous lag-0 value, and the
    lag with the largest-magnitude cross-correlation.
    """
    a = _standardize(prewhiten(x, method))
    b = _standardize(prewhiten(y, method))
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    lags, values = list(range(-max_lag, max_lag + 1)), []
    for k in lags:
        if abs(k) >= n:  # a short series (n <= max_lag) has no overlap at this lag
            values.append(float("nan"))
            continue
        av, bv = (a[: n - k], b[k:]) if k >= 0 else (a[-k:], b[: n + k])
        values.append(float(np.dot(av, bv) / n))
    band = 1.96 / np.sqrt(effective_n(prewhiten(y, method))) if n else float("nan")
    finite = np.isfinite(values)
    peak = int(np.nanargmax(np.where(finite, np.abs(values), -1.0))) if finite.any() else lags.index(0)
    return {"lags": lags, "values": values, "band": float(band),
            "lag0": values[lags.index(0)], "peak_lag": lags[peak], "peak_value": values[peak]}


def standardized_ols(y, columns, method="difference"):
    """OLS of prewhitened y on prewhitened, standardized regressors — RQ1's single system.

    `columns` is a dict name -> series (the topology metrics). Prewhitening removes the shared
    training trend so coefficients reflect co-movement, not both drifting over time. Regressors
    are z-scored so coefficients are directly comparable. Returns standardized coefficients with
    t-statistics, adjusted R², and the fitted series (in prewhitened space).

    Topology metrics are mutually collinear (edges/density/active-nodes move together, and some are
    equal by construction), which would otherwise make the design rank-deficient and produce huge
    cancelling coefficients. We therefore drop constant and aliased (near-duplicate) columns before
    fitting and return NaN for them, so every reported coefficient and t-statistic comes from a
    full-rank fit. A constant response yields NaN adjusted R² (nothing to explain) rather than a
    spurious 1.0. `rank`/`kept` report how many predictors survived, and `status` maps each predictor
    to 'kept', 'constant' (no variation), 'aliased' (collinear with a kept one) or 'degenerate'.
    """
    names = list(columns)
    yv = _standardize(prewhiten(y, method))
    whitened = [prewhiten(columns[name], method) for name in names]
    n = min([len(yv)] + [len(c) for c in whitened]) if whitened else len(yv)
    yv = yv[:n]
    nan = np.full(len(names), np.nan)
    degenerate = {"names": names, "coef": nan, "t": nan, "adj_r2": float("nan"),
                  "fitted": np.zeros(n), "y": yv, "n": int(n), "dof": 0, "rank": 0, "kept": [],
                  "status": ["degenerate"] * len(names)}
    # Nothing to explain: a constant (prewhitened) response, no regressors, or too few points.
    if not names or n < 3 or np.allclose(yv, 0.0):
        return degenerate
    standardized = np.column_stack([_standardize(c[:n]) for c in whitened])
    kept = _independent_columns(standardized)
    if not kept:  # every regressor is constant: the response varies but there is nothing to fit it with
        return {**degenerate, "status": ["constant"] * len(names)}
    # Why each predictor was (not) used: kept, constant (zero-variance column), or aliased (collinear).
    keptset = set(kept)
    status = ["kept" if j in keptset else ("constant" if not standardized[:, j].any() else "aliased")
              for j in range(len(names))]
    design = np.column_stack([np.ones(n)] + [standardized[:, j] for j in kept])
    beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
    residual = yv - design @ beta
    dof = max(1, n - design.shape[1])
    covariance = np.linalg.pinv(design.T @ design) * (residual @ residual) / dof
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    t = beta / (se + 1e-12)
    r2 = 1 - (residual @ residual) / ((yv @ yv) + 1e-12)
    adjusted = 1 - (1 - r2) * (n - 1) / dof
    # Scatter the full-rank fit back onto the original predictor list; aliased/constant -> NaN.
    coef, tfull = np.full(len(names), np.nan), np.full(len(names), np.nan)
    for slot, j in enumerate(kept, start=1):
        coef[j], tfull[j] = beta[slot], t[slot]
    return {"names": names, "coef": coef, "t": tfull, "adj_r2": float(adjusted),
            "fitted": design @ beta, "y": yv, "n": int(n), "dof": int(dof),
            "rank": len(kept), "kept": [names[j] for j in kept], "status": status}


# Kernel cost models pool all columns into one Gram matrix, so their cost magnitude does NOT grow
# with the number of columns; additive costs (l1/l2/normal/…) sum per-column residuals and so do.
_POOLED_COST_MODELS = {"rbf", "cosine"}


def _standardize_columns(x):
    """Z-score every column of a complete (NaN-free) matrix; constant columns become zeros."""
    return np.column_stack([_standardize(x[:, j]) for j in range(x.shape[1])])


def _pelt(x, model, penalty, min_size):
    """Segment ends of a complete matrix by PELT. For the rbf cost, ruptures' compiled KernelCPD gives
    the same cuts as Pelt about 100 times faster (0.3 instead of 40 ms for a training run)."""
    import ruptures

    if model == "rbf":
        found = ruptures.KernelCPD(kernel="rbf", min_size=min_size, jump=1).fit(x).predict(pen=penalty)
    else:
        found = ruptures.Pelt(model=model, min_size=min_size, jump=1).fit(x).predict(pen=penalty)
    return [int(end) for end in found]


def _log_growth(x):
    """Log of each column's height above its minimum, as a fraction of its range.

    The offset is relative (1% of the range), so the result does not depend on the units and the
    lowest checkpoint does not turn into an extreme outlier, as it does with a tiny absolute offset."""
    low = np.nanmin(x, axis=0)
    span = np.nanmax(x, axis=0) - low
    return np.log((x - low) / np.where(span > 0, span, 1.0) + 0.01)


def change_points(series, model="rbf", penalty=None, n_bkps=None, log_transform=False, min_size=3):
    """Segment a trajectory into phases (ruptures).

    With n_bkps set, uses Binseg for an exact count; otherwise Pelt with a BIC-like penalty.
    Pre-log the series when it grows multiplicatively so exponential rise is not chopped into
    several false linear segments. Returns segment end indices (the last equals len(series)).

    A kernel cost (rbf) does not depend on the units of the series, so its penalty must not either:
    the series is standardized first and the penalty is log(n). Scaling the penalty by the raw variance
    gave no cuts for large-valued signals (edges) and dozens for small-valued ones (PageRank). The l2
    cost and its penalty both scale with the variance, so they need no standardizing.
    """
    import ruptures

    x = _asarray(series)
    if log_transform:
        x = _log_growth(x)
    signal = x.reshape(-1, 1)
    if model in _POOLED_COST_MODELS:
        signal = _standardize_columns(signal)
    if n_bkps is not None:
        return ruptures.Binseg(model=model, min_size=min_size, jump=1).fit(signal).predict(n_bkps=n_bkps)
    variance = 1.0 if model in _POOLED_COST_MODELS else np.nanvar(x)
    pen = penalty if penalty is not None else float(np.log(len(x)) * variance + 1e-9)
    return _pelt(signal, model, pen, min_size)


# Version of the regime definition, stored with precomputed paths so that outdated ones are not read.
# 2: prewhitened series standardized before fitting; undefined checkpoints left out; best of several starts.
HMM_VERSION = 2
HMM_STARTS = 5


def _fit_hmm(x, n_states, n_iter, seed):
    """Gaussian HMM with the highest likelihood out of HMM_STARTS starting points.

    Fitting only finds a local optimum: on the measured signals one start in two was clearly worse than
    the best of ten. Deterministic given the seed. Raises the last error when no start can be fitted."""
    from hmmlearn import hmm

    best, top, error = None, -np.inf, None
    for start in range(seed, seed + HMM_STARTS):
        try:
            model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag",
                                    n_iter=n_iter, random_state=start).fit(x)
            score = model.score(x)
        except ValueError as exc:
            error = exc
            continue
        if score > top + 1e-6:
            best, top = model, score
    if best is None:
        raise error or ValueError("No HMM could be fitted")
    return best


def hmm_regimes(series, n_states=3, method="difference", n_iter=100, seed=0):
    """Recurring regimes via a Gaussian HMM over the prewhitened series (hmmlearn).

    Fitting on first-differences lets a single 'calm' or 'turbulent' state recur rather than
    forcing strictly ordered phases. Returns the per-step state path, posteriors and state means.

    The prewhitened series is standardized for the fit: hmmlearn's variance floor and prior are
    absolute (about 1e-3 to 1e-2), so a small-valued signal (PageRank, betweenness) would otherwise
    collapse into a single state. The returned means are in the units of the prewhitened series.
    """
    raw = prewhiten(series, method).reshape(-1, 1)
    x = _standardize_columns(raw)
    model = _fit_hmm(x, n_states, n_iter, seed)
    return {"states": model.predict(x), "posteriors": model.predict_proba(x),
            "means": model.means_.ravel() * raw.std() + raw.mean(), "method": method}


def regime_path(series, n_states=3, method="difference", n_iter=100, seed=0):
    """Per-step HMM regime label aligned to the input length (prewhitening drops one point, so the
    first label is duplicated). Shared by the live RQ3 path and the offline hmm_regimes feature
    table so stored and on-the-fly labels agree exactly. Deterministic given the fixed seed."""
    n = int(np.asarray(series, dtype=float).size)
    if n < 3:
        return [0] * n
    states = [int(s) for s in hmm_regimes(series, n_states=n_states, method=method,
                                          n_iter=n_iter, seed=seed)["states"]]
    return ([states[0]] + states)[:n] if len(states) == n - 1 else states[:n]


def _as_matrix(matrix):
    x = np.asarray(matrix, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def joint_change_points(matrix, model="rbf", n_bkps=None, log_transform=False, min_size=3):
    """Segment a multivariate trajectory (n_steps × n_series) into *shared* phases (ruptures).

    Unlike change_points (one column), this fits a single segmentation over all columns at once, so a
    breakpoint is a step where the series shift together. With n_bkps set, uses Binseg for an exact
    count; otherwise Pelt with a penalty that matches how the cost model scales. Additive costs (l2,
    l1, normal, …) sum the per-column residuals, so their penalty is log(n)·d·(mean column variance).
    Kernel costs (rbf, cosine) pool all columns into one Gram matrix whose magnitude depends on
    neither d nor the units, so the columns are standardized and the penalty is log(n): multiplying it
    by d would suppress every real break, and averaging the variance over constant columns shrinks it
    until noise is cut into pieces.
    Pre-log each column when it grows multiplicatively. Returns segment end indices (last == n_steps)."""
    import ruptures

    x = _as_matrix(matrix)
    if log_transform:
        x = _log_growth(x)
    pooled = model in _POOLED_COST_MODELS
    if pooled:
        x = _standardize_columns(x)
    n, d = x.shape
    if n_bkps is not None:
        return ruptures.Binseg(model=model, min_size=min_size, jump=1).fit(x).predict(n_bkps=n_bkps)
    scale = 1.0 if pooled else d * np.nanmean(np.nanvar(x, axis=0))
    pen = float(np.log(n) * scale + 1e-9)
    return _pelt(x, model, pen, min_size)


def joint_regime_path(matrix, n_states=3, method="difference", n_iter=100, seed=0):
    """Per-step *shared* HMM regime label for a multivariate trajectory (n_steps × n_series).

    Multivariate analogue of regime_path: prewhitens and standardizes each column, fits one Gaussian HMM (diagonal
    covariance) over all columns jointly, and returns one state per step aligned to the input length
    (prewhitening drops one point, so the first label is duplicated). Deterministic given the seed."""
    x = _as_matrix(matrix)
    n = x.shape[0]
    if n < 3:
        return [0] * n
    whitened = _standardize_columns(np.column_stack([prewhiten(x[:, j], method) for j in range(x.shape[1])]))
    model = _fit_hmm(whitened, n_states, n_iter, seed)
    states = [int(s) for s in model.predict(whitened)]
    return ([states[0]] + states)[:n] if len(states) == n - 1 else states[:n]
