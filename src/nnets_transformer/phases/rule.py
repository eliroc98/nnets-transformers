"""Before / learning / after phases of one score curve. Uses the score only, never a graph metric."""
import numpy as np

RULE_VERSION = 1
EARLY = 512         # checkpoints up to this step give the starting level
LAST = 10           # this many final checkpoints give the final level
WINDOW = 5          # running median, in checkpoints
LEARNED = .1        # smallest gain counted as learning the task
SMALL = .02         # smallest gain counted as any change
MIN_CHECKPOINTS = 5  # shortest phase that can be described
CROSSINGS = ("stay", "sustained", "first")


def smooth(y, window=WINDOW):
    """Centred running median; the window shrinks at both ends."""
    half = window // 2
    return np.array([np.median(y[max(0, i - half):i + half + 1]) for i in range(len(y))])


def crossing(curve, level, how):
    """Index of the first checkpoint at or above `level`, or None.

    stay: and never below it again; sustained: for WINDOW checkpoints in a row; first: at least once."""
    above = curve >= level
    if how == "first":
        ok = above
    elif how == "sustained":
        ok = np.array([above[i:i + WINDOW].all() and i + WINDOW <= len(above) for i in range(len(above))])
    elif how == "stay":
        ok = np.logical_and.accumulate(above[::-1])[::-1]
    else:
        raise ValueError(f"Unknown crossing: {how}")
    return int(np.argmax(ok)) if ok.any() else None


def phases(steps, score, how="stay", low=.1, high=.9):
    """{kind, start, end, gain, peak, onset, saturation, lengths}.

    kind: learned, lost (more than half of the best gain is gone at the end), small gain, not learned.
    onset / saturation are indices of the first learning and first after checkpoint; None unless learned.
    lengths are checkpoints before, during and after learning."""
    steps, score = np.asarray(steps), np.asarray(score, float)
    ok = np.isfinite(score)
    if not ok.all():
        raise ValueError("Drop undefined checkpoints first")
    curve = smooth(score)
    start, end, peak = float(np.median(score[steps <= EARLY])), float(np.median(score[-LAST:])), float(curve.max())
    gain = end - start
    if peak - start >= LEARNED and gain < .5 * (peak - start):
        kind = "lost"
    else:
        kind = "learned" if gain >= LEARNED else "small gain" if gain >= SMALL else "not learned"
    out = dict(kind=kind, start=start, end=end, gain=gain, peak=peak, onset=None, saturation=None, lengths=None)
    if kind in ("learned", "small gain"):
        a, b = (crossing(curve, start + share * gain, how) for share in (low, high))
        if a is not None and b is not None:
            out.update(onset=a, saturation=b, lengths=(a, b - a, len(score) - b))
    return out


def placements(lengths, minimum=MIN_CHECKPOINTS):
    """How many other positions the learning phase could take, keeping its length and `minimum` checkpoints around it."""
    before, during, after = lengths
    return max(0, before + after - 2 * minimum)
