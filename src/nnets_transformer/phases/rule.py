"""Flat / rising / stable phases of one score curve. Uses the score only, never a graph metric.

Start of learning: the first checkpoint above the flat beginning from which the score, followed from the beginning of
training to WINDOW checkpoints ahead, is significantly rising. Dips are allowed.
End of learning: the first checkpoint that looks like the ones after it, with no significant trend over the next 10, 20
or 40 checkpoints.
Learned: the median score from the start on, and the final score, are above the flat beginning."""
import numpy as np
from scipy.stats import norm, t as student

RULE_VERSION = 3
FLAT = 256                # checkpoints up to this step are the flat beginning
WINDOW = 15               # checkpoints ahead in the test for the start
ALPHA = .01               # one-sided level for the start
STABLE = (10, 20, 40)     # checkpoints ahead in the tests for the end
STABLE_ALPHA = .05        # two-sided level for the end
TAIL = 60                 # last checkpoints, used to measure how similar neighbouring checkpoints are
LAST = 10                 # last checkpoints, used for the final score
STRONG = .1               # rise reported as a strong one
MIN_CHECKPOINTS = 5       # shortest phase that can be described


def limits(values, alpha):
    """Two-sided (1 - alpha) prediction limits for one more value like these."""
    n = len(values)
    half = student.ppf(1 - alpha / 2, n - 1) * np.std(values, ddof=1) * np.sqrt(1 + 1 / n)
    return float(np.mean(values) - half), float(np.mean(values) + half)


def inflation(score):
    """Variance factor (1 + r) / (1 - r) for the lag-one correlation r of the detrended last checkpoints."""
    y = score[-TAIL:]
    i, j = np.triu_indices(len(y), 1)
    rest = y - np.median((y[j] - y[i]) / (j - i)) * np.arange(len(y))
    rest = rest - rest.mean()
    power = rest @ rest
    r = np.clip(rest[1:] @ rest[:-1] / power, 0, .9) if power > 0 else 0.
    return float((1 + r) / (1 - r))


def trend(values, factor=1.):
    """Mann-Kendall z: positive when later values tend to be higher, whatever the shape of the rise."""
    n = len(values)
    i, j = np.triu_indices(n, 1)
    total = np.sign(values[j] - values[i]).sum()
    ties = np.unique(values, return_counts=True)[1]
    variance = (n * (n - 1) * (2 * n + 5) - (ties * (ties - 1) * (2 * ties + 5)).sum()) / 18 * factor
    return float((total - np.sign(total)) / np.sqrt(variance)) if variance > 0 else 0.


def find_start(score, flat, threshold, window=WINDOW, alpha=ALPHA):
    """Index of the start of learning after `flat` early checkpoints, or None."""
    factor, needed = inflation(score), norm.ppf(1 - alpha)
    for i in range(flat, len(score) - window + 1):
        above = score[i] > threshold and np.median(score[i:i + MIN_CHECKPOINTS]) > threshold
        if above and trend(score[:i + window], factor) > needed:
            return i
    return None


def find_end(score, start, windows=STABLE, alpha=STABLE_ALPHA):
    """Index of the first stable checkpoint from `start` on, or None."""
    factor, needed = inflation(score), norm.ppf(1 - alpha / 2)
    for i in range(start, len(score) - max(windows) + 1):
        low, high = limits(score[i + 1:i + 1 + sorted(windows)[len(windows) // 2]], ALPHA)
        if low <= score[i] <= high and all(abs(trend(score[i:i + w], factor)) < needed for w in windows):
            return i
    return None


def phases(steps, score, flat=FLAT, window=WINDOW, alpha=ALPHA, windows=STABLE, stable_alpha=STABLE_ALPHA):
    """{kind, baseline, threshold, median_after, rise, strong, start, stable, lengths}.

    kind: learned, not kept (it starts, but the later or the final score is not above the flat beginning), no start.
    start / stable are checkpoint indices; lengths are the checkpoints flat, rising and stable."""
    steps, score = np.asarray(steps), np.asarray(score, float)
    if not np.isfinite(score).all():
        raise ValueError("Drop undefined checkpoints first")
    n = int((steps <= flat).sum())
    if n < 3:
        raise ValueError("At least three flat checkpoints are needed")
    baseline, threshold = float(np.mean(score[:n])), limits(score[:n], 2 * alpha)[1]
    out = dict(kind="no start", baseline=baseline, threshold=threshold, median_after=None, rise=None, strong=False,
               start=None, stable=None, lengths=None)
    start = find_start(score, n, threshold, window, alpha)
    if start is None:
        return out
    median, final = float(np.median(score[start:])), float(np.median(score[-LAST:]))
    learned = min(median, final) > threshold
    out.update(start=start, median_after=median, rise=median - baseline, strong=learned and median - baseline >= STRONG,
               kind="learned" if learned else "not kept")
    stable = find_end(score, start, windows, stable_alpha) if learned else None
    if stable is not None:
        out.update(stable=stable, lengths=(start, stable - start, len(score) - stable))
    return out
