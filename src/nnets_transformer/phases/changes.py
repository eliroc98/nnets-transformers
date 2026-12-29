"""Which metrics clearly change from one phase to the next, and what each change is called.

Neighbouring checkpoints are related, so they count as fewer independent ones: the lag-1 autocorrelation of each metric is
estimated over all phases of a setting. Three questions per metric and transition: did the level shift, did the fluctuation
around the trend grow or shrink, did a steady drift begin or end. A change is clear if it survives the false discovery rate
over everything asked in that setting and is also large."""
import numpy as np
from scipy import stats

from .graph import overlap, own

MIN_SPREAD, MIN_DRIFT = 5, 8  # checkpoints needed in both phases
LARGE, TIMES, TREND, RATE = .474, 1.5, 2., .05  # overlap (Cliff's delta) called large; ratio of spreads; drift in spreads; false discovery rate


def detrend(x):
    """(residuals of a line, its slope) per column."""
    t = np.arange(len(x)) - (len(x) - 1) / 2
    slope = t @ x / (t @ t)
    return x - x.mean(0) - t[:, None] * slope, slope


def related(parts, used):
    """Lag-1 autocorrelation per column over several residual series, corrected for its bias in short ones (`used` fitted terms)."""
    top, low = (sum(f(v) for v in parts) for f in (lambda v: (v[1:] * v[:-1]).sum(0), lambda v: (v ** 2).sum(0)))
    r = np.divide(top, low, out=np.zeros_like(top), where=low > 1e-18)
    n = sum(map(len, parts))
    return np.clip(r + len(parts) * (used + (1 + used) * r) / n, 0, .95)


def inflation(n, r):
    """How many times larger the variance of a mean of n checkpoints is than if they were independent."""
    k = np.arange(1, n)
    return 1 + 2 * ((1 - k / n)[:, None] * r[None] ** k[:, None]).sum(0)


def differ(x, y, r, line=False):
    """Two-sided p-values that two stretches have the same mean. The variance of a stretch is never taken below that of both pooled,
    because a few checkpoints can agree by luck. With `line`, a steady drift inside a long stretch is not counted as noise."""
    parts = []
    for v in (x, y):
        n, c = len(v), inflation(len(v), r)
        noise = (detrend(v)[0] ** 2).sum(0) / (n - 2) if line and n >= MIN_DRIFT else v.var(0, ddof=1)
        true = noise / np.maximum(1 - (c - 1) / (n - 1), .1)  # related checkpoints understate the variance
        parts.append((n, c, true, np.maximum(n / c - 1, .5)))
    (n, c, a, f), (m, d, b, g) = parts
    pooled = (f * a + g * b) / (f + g)
    va, vb = np.maximum(a, pooled if n < MIN_DRIFT else 0) * c / n, np.maximum(b, pooled if m < MIN_DRIFT else 0) * d / m
    fa, fb = (f + g if n < MIN_DRIFT else f), (f + g if m < MIN_DRIFT else g)
    total, gap = va + vb, np.abs(x.mean(0) - y.mean(0))
    df = np.divide(total ** 2, va ** 2 / fa + vb ** 2 / fb, out=np.ones_like(total), where=total > 1e-24)
    t = np.divide(gap, np.sqrt(total), out=np.where(gap > 1e-9, np.inf, 0.), where=total > 1e-24)
    return 2 * stats.t.sf(t, df)


def discoveries(p, rate=RATE):
    """Benjamini-Hochberg q-values; nan stays nan."""
    q, at = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    order = at[np.argsort(p[at])]
    q[order] = np.minimum.accumulate((p[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1]
    return q


def changes(values, phases):
    """One dict per transition with arrays over the metrics: for "level", "spread" and "drift" the sign of a clear change (0: none),
    and p, q and size of each."""
    x = [values[own(a, b, len(values) - 1)] for a, b in phases]
    rest = [detrend(v) for v in x if len(v) >= MIN_SPREAD]
    rs = related([v for v, _ in rest], 2) if rest else related([v - v.mean(0) for v in x], 1)
    trend = []
    for v in x:
        if len(v) < MIN_DRIFT:
            trend.append(None)
            continue
        e, slope = detrend(v)
        t = np.arange(len(v)) - (len(v) - 1) / 2
        sd = np.sqrt((e ** 2).sum(0) / (len(v) - 2))
        error = sd / np.sqrt(t @ t) * np.sqrt((1 + rs) / (1 - rs))
        free = np.maximum((len(v) - 2) * (1 - rs) / (1 + rs), 1)
        score = np.divide(np.abs(slope), error, out=np.zeros_like(sd), where=error > 1e-12)
        trend.append((np.sign(slope), 2 * stats.t.sf(score, free), np.abs(slope) * (len(v) - 1) >= TREND * sd))
    out, nan = [], np.full(values.shape[1], np.nan)
    for i, (u, v) in enumerate(zip(x, x[1:])):
        d = dict(p_level=differ(u, v, rs, True), size_level=overlap(u, v), p_spread=nan, size_spread=nan, p_drift=nan)
        if min(len(u), len(v)) >= MIN_SPREAD:
            a, b = (np.abs(detrend(w)[0]) * np.sqrt(len(w) / (len(w) - 2)) for w in (u, v))
            d["p_spread"] = differ(a, b, rs ** 2)  # sizes of residuals are related less than the residuals
            sa, sb = (np.sqrt((w ** 2).mean(0)) for w in (a, b))
            d["size_spread"] = np.log2(np.maximum(sb, 1e-9) / np.maximum(sa, 1e-9))
        if trend[i] and trend[i + 1]:
            d["p_drift"] = trend[i + 1][1]
            d["before_drift"] = trend[i]
        out.append(d)
    keys = [(i, k) for i in range(len(out)) for k in ("p_level", "p_spread", "p_drift")]
    q = discoveries(np.concatenate([out[i][k] for i, k in keys])).reshape(len(keys), -1)
    for (i, k), v in zip(keys, q):
        out[i]["q" + k[1:]] = v
    for i, d in enumerate(out):
        with np.errstate(invalid="ignore"):
            d["level"] = np.where((d["q_level"] < RATE) & (np.abs(d["size_level"]) >= LARGE), np.sign(d["size_level"]), 0)
            d["spread"] = np.where((d["q_spread"] < RATE) & (np.abs(d["size_spread"]) >= np.log2(TIMES)), np.sign(d["size_spread"]), 0)
        d["drift"] = np.zeros(values.shape[1])
        if (was := d.pop("before_drift", None)) is not None:
            (way, _, big), (way0, p0, big0) = trend[i + 1], was
            now, before = (d["q_drift"] < RATE) & big, (p0 < RATE) & big0
            d["drift"] = np.where(now & ~(before & (way0 == way)), way, 0)
    return out


# metric, or its beginning: (name if higher, what it means), (name if lower, what it means)
_EVEN = ("Evens out", "the typical node gets a larger part, so {} is shared by more nodes"), ("Concentrates", "the typical node gets a smaller part, so {} gathers in a few nodes")
NAMES = {
    "node_fraction": (("More nodes join", "more of the possible nodes have a connection"), ("Nodes drop out", "fewer of the possible nodes have a connection")),
    "edges_per_node": (("Densifies", "each node has more connections"), ("Thins out", "each node has fewer connections")),
    "betweenness": (("More relayed", "the shortest paths pass through more nodes in between"), ("More direct", "the shortest paths pass through fewer nodes in between")),
    "closeness_in": (("Easier to reach", "nodes are fewer steps away from the nodes that influence them"), ("Harder to reach", "nodes are more steps away from the nodes that influence them, or are influenced by fewer")),
    "closeness_out": (("Reaches further", "nodes influence others in fewer steps, or influence more of them"), ("Reaches less", "nodes need more steps to influence others, or influence fewer of them")),
    "in_strength": tuple((n, w.format("incoming influence")) for n, w in _EVEN),
    "out_strength": tuple((n, w.format("outgoing influence")) for n, w in _EVEN),
    "pagerank": tuple((n, w.format("importance (PageRank)")) for n, w in _EVEN),
    "hub churn": (("Reshuffles", "more hubs are replaced from one checkpoint to the next"), ("Settles", "more hubs stay the same from one checkpoint to the next")),
    "hub comp": (("Takes over", "this component type makes up more of the hubs"), ("Steps back", "this component type makes up less of the hubs")),
}
FORM = {("spread", 1): ("More unstable", "↔", "jumps up and down more around its trend"), ("spread", -1): ("Steadier", "›‹", "stays closer to its trend"),
        ("drift", 1): ("Starts drifting up", "↗", "now rises steadily within the phase"), ("drift", -1): ("Starts drifting down", "↘", "now falls steadily within the phase")}


def named(metric, sign):
    """(name, meaning) of a clear shift of a metric's level."""
    key = metric.split(":")[0] if metric.startswith("hub ") else metric.split(" /")[0].split(" (")[0]
    return NAMES[key][0 if sign > 0 else 1]
