"""Flat / rising / settled phases of one score curve. Uses the score only, never a graph metric.

Start: the first checkpoint of a run of SUSTAINED that all lie significantly above the flat beginning.
Learned: the median score from the start on is above that same threshold."""
import numpy as np
from scipy.stats import t as student

RULE_VERSION = 2
FLAT = 256           # checkpoints up to this step are the flat beginning
ALPHA = .01          # one-sided level of the prediction limit for one new checkpoint
MIN_RISE = .01       # smallest rise that counts: some flat beginnings have almost no variation at all
SUSTAINED = 5        # checkpoints in a row
SETTLED = .9         # the rise ends at this share of the way to the median of the last LAST checkpoints
LAST = 10
STRONG = .1          # rise reported as a strong one
MIN_CHECKPOINTS = 5  # shortest phase that can be described


def sustained(above, length=SUSTAINED):
    """Index of the first of `length` true values in a row, or None."""
    return next((i for i in range(len(above) - length + 1) if above[i:i + length].all()), None)


def flat_limit(score, alpha=ALPHA, min_rise=MIN_RISE):
    """(mean, upper limit) of the flat beginning: a prediction limit for one more checkpoint like these."""
    n, mean = len(score), float(np.mean(score))
    if n < 3:
        raise ValueError("At least three flat checkpoints are needed")
    return mean, mean + max(float(student.ppf(1 - alpha, n - 1) * np.std(score, ddof=1) * np.sqrt(1 + 1 / n)), min_rise)


def phases(steps, score, flat=FLAT, alpha=ALPHA, min_rise=MIN_RISE):
    """{kind, baseline, threshold, median_after, rise, strong, start, settled, lengths}.

    kind: learned, not kept (it starts, but the median afterwards is not above the threshold), no start.
    start / settled are checkpoint indices; lengths are the checkpoints flat, rising and settled."""
    steps, score = np.asarray(steps), np.asarray(score, float)
    if not np.isfinite(score).all():
        raise ValueError("Drop undefined checkpoints first")
    early = steps <= flat
    baseline, threshold = flat_limit(score[early], alpha, min_rise)
    out = dict(kind="no start", baseline=baseline, threshold=threshold, median_after=None, rise=None, strong=False,
               start=None, settled=None, lengths=None)
    start = sustained((score > threshold) & ~early)
    if start is None:
        return out
    median = float(np.median(score[start:]))
    end = float(np.median(score[-LAST:]))
    out.update(start=start, median_after=median, rise=median - baseline, strong=median - baseline >= STRONG,
               kind="learned" if median > threshold else "not kept")
    if end > threshold:
        after = sustained(score[start:] >= baseline + SETTLED * (end - baseline))
        if after is not None:
            out.update(settled=start + after, lengths=(start, after, len(score) - start - after))
    return out
