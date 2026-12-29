"""Phases of one score curve, found from the curve alone: no fixed number, order, direction or names.

Connected straight lines are fitted to the whole curve, one line per phase, over checkpoints. A cut is a bend between two
lines. Any number of bends is tried, and each must improve the fit by more than EVIDENCE. Every checkpoint is judged
against the noise around it, because curves are often far noisier late in training than at the start. A steep phase is
judged by its own error, so that a rise that is not quite straight cannot hide what follows it. The lines stay within the
observed scores. Only then is each phase described (rising, falling or flat, and how fast) and the setting labelled as learned or not."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import norm, t as student

RULE_VERSION = 7
EVIDENCE = 18.   # needed per bend, as twice the log-likelihood ratio; set on simulated curves (about 5% get too many bends)
QUIET = 3.       # a stretch counts as at most this many times quieter than usual, so that tiny drifts are not phases
SHORTEST = 3     # checkpoints between two bends
STEEP = .033     # share of the fitted range per checkpoint from which a phase is judged by its own error
SMALL = .1       # a phase that changes by less than this share of the fitted range is called flat
MOST = 12        # largest number of bends tried
TAIL = 60        # last checkpoints, used to measure how similar neighbouring checkpoints are
FLAT = 256       # "learned" compares the score with the checkpoints up to this step
LAST = 10        # last checkpoints, used for the final score
STRONG = .1      # rise reported as a strong one


def upper_limit(values, alpha=.01):
    """Highest value expected (one-sided) for one more checkpoint like these."""
    n = len(values)
    return float(np.mean(values) + student.ppf(1 - alpha, n - 1) * np.std(values, ddof=1) * np.sqrt(1 + 1 / n))


def without_dips(score, side=3, limit=4.):
    """Replace isolated checkpoints far from the median of their neighbours (Hampel filter). Jumps and sharp peaks are
    kept: a checkpoint that continues the line through the `side` checkpoints before or after it is never replaced."""
    n, extend = len(score), np.linalg.pinv(np.column_stack([np.ones(side), np.arange(side, 0, -1.)]))[0]
    middle = np.array([np.median(score[max(0, i - side):i + side + 1]) for i in range(n)])
    away = np.abs(score - middle)
    usual = np.array([1.4826 * np.median(away[max(0, i - 10):i + 11]) for i in range(n)])
    for i in range(n):
        if i >= side:
            away[i] = min(away[i], abs(score[i] - extend @ score[i - side:i]))
        if i < n - side:
            away[i] = min(away[i], abs(score[i] - extend @ score[i + 1:i + side + 1][::-1]))
    return np.where(away > limit * np.maximum(usual, 1e-12), middle, score)


def inflation(score):
    """Variance factor (1 + r) / (1 - r) for the lag-one correlation r of the detrended last checkpoints."""
    y = score[-TAIL:]
    i, j = np.triu_indices(len(y), 1)
    rest = y - np.median((y[j] - y[i]) / (j - i)) * np.arange(len(y))
    rest = rest - rest.mean()
    power = rest @ rest
    r = np.clip(rest[1:] @ rest[:-1] / power, 0, .9) if power > 0 else 0.
    return float((1 + r) / (1 - r))


def local_noise(score, side=10):
    """Noise around each checkpoint: median size of the second differences over 21 checkpoints, at least 1/QUIET of the
    median over the whole curve; None if the curve has no noise to measure."""
    size = np.abs(np.diff(score, 2)) / np.sqrt(6) / .6745
    size = np.r_[size[0], size, size[-1]]
    usual = np.median(size)
    if usual <= 1e-12:
        return None
    return np.maximum([np.median(size[max(0, i - side):i + side + 1]) for i in range(len(size))], usual / QUIET)


def weights(score):
    """1 / local noise, with a mean square of 1."""
    noise = local_noise(score)
    return np.ones(len(score)) if noise is None else 1 / noise / np.sqrt(np.mean(1 / noise ** 2))


def fit(score, bends, w):
    """(values at the first checkpoint, the bends and the last one, fitted curve, design): connected lines by weighted
    least squares, kept within the observed scores."""
    knots = [0, *bends, len(score) - 1]
    design = np.column_stack([np.interp(np.arange(len(score)), knots, row) for row in np.eye(len(knots))])
    values = np.linalg.lstsq(design * w[:, None], score * w, rcond=None)[0]
    low, high = score.min(), score.max()
    if high > low and (values.min() < low or values.max() > high):
        values = lsq_linear(design * w[:, None], score * w, (low, high), method="bvls").x
    return values, design @ values, design


def trust(score, bends, w):
    """`w` with every steep phase that fits worse than the rest of the curve weighted down to the error of the rest, and the bends around the
    steep phases.    The checkpoint where it begins keeps its weight, since it also ends the phase before."""
    values, line, _ = fit(score, bends, w)
    knots, rest = [0, *bends, len(score) - 1], ((score - line) * w) ** 2
    steep = [(a, b) for a, b, p, q in zip(knots, knots[1:], values, values[1:]) if abs(q - p) > STEEP * (b - a) * max(np.ptp(line), 1e-12)]
    inside = np.zeros(len(score), bool)
    for a, b in steep:
        inside[a + 1:b + 1] = True
    if not steep or inside.all():
        return w, []
    usual, out = max(rest[~inside].mean(), 1e-300), w.copy()
    for a, b in steep:
        out[a + 1:b + 1] = w[a + 1:b + 1] / np.sqrt(max(rest[a + 1:b + 1].mean() / usual, 1))
    return out, sorted({b for part in steep for b in part} - {0, len(score) - 1})


class Lines:
    """Connected lines through `score` by weighted least squares, for a growing number of bends."""

    def __init__(self, score, shortest=SHORTEST, most=MOST, time=None, w=None):
        n = len(score)
        time = np.arange(n, dtype=float) if time is None else np.asarray(time, float)
        time = (time - time[0]) / (time[-1] - time[0])
        self.score, self.shortest, self.most, index = score - score.mean(), shortest, most, np.arange(n)
        self.line, self.hinges = np.column_stack([np.ones(n), time]), np.maximum(time[:, None] - time[None], 0)
        self.index, self.apart = index, index[None] - index[:, None] >= shortest
        w = (weights(score) if w is None else w)[:, None]
        self.score, self.line, self.hinges = self.score * w[:, 0], self.line * w, self.hinges * w
        self.size = np.maximum((self.hinges ** 2).sum(0), 1e-12)

    def add(self, bends, count):
        """(bends, squared error) after adding the best `count` (0, 1 or 2) bends to `bends`."""
        q = np.linalg.qr(np.column_stack([self.line, self.hinges[:, bends]]))[0]
        rest = self.score - q @ (q.T @ self.score)
        error = float(rest @ rest)
        if count == 0:
            return list(bends), error
        free = (self.index >= self.shortest) & (self.index <= len(rest) - 1 - self.shortest)
        for b in bends:
            free &= np.abs(self.index - b) >= self.shortest
        left = self.hinges - q @ (q.T @ self.hinges)
        fit, size = left.T @ rest, (left ** 2).sum(0)
        free &= size > 1e-10 * self.size
        size = np.where(free, size, 1.)
        if count == 1:
            gain = np.where(free, fit ** 2 / size, -1)
            new = [int(gain.argmax())]
        else:
            cross = left.T @ left
            det = size[:, None] * size[None] - cross ** 2
            ok = free[:, None] & free[None] & self.apart & (det > 1e-8 * size[:, None] * size[None])
            top = fit[:, None] ** 2 * size[None] - 2 * fit[:, None] * fit[None] * cross + fit[None] ** 2 * size[:, None]
            gain = np.where(ok, top / np.where(ok, det, 1), -1)
            new = [int(k) for k in np.unravel_index(gain.argmax(), gain.shape)]
        best = float(gain.max())
        return (sorted([*bends, *new]), error - best) if best >= 0 else (list(bends), np.inf)

    def settle(self, bends, error, kept=()):
        """Move one bend at a time, except `kept`, while that improves the fit."""
        while True:
            before = error
            for b in list(bends):
                if b in bends and b not in kept:
                    moved, new = self.add([k for k in bends if k != b], 1)
                    if new < error * (1 - 1e-9):
                        bends, error = moved, new
            if error >= before * (1 - 1e-9):
                return bends, error

    def path(self, kept=()):
        """[(bends, squared error)] for 0, 1, 2, ... bends besides `kept`."""
        out = [self.add(list(kept), 0)]
        while len(out) <= self.most:
            options = [self.add(out[-1][0], 1)] + ([self.add(out[-2][0], 2)] if len(out) > 1 else [])
            best = min(options, key=lambda o: o[1])
            if not np.isfinite(best[1]):
                break
            out.append(self.settle(*best, kept))
        return out


def find_bends(score, evidence=EVIDENCE, shortest=SHORTEST, dips=False, time=None):
    """Checkpoint indices of the bends, as many as the curve supports. `dips` keeps isolated outliers in the fit."""
    score = np.asarray(score, float)
    if np.ptp(score) == 0:
        return []
    y = score if dips else without_dips(score)
    scale = len(y) / inflation(y)
    floor = 1e-12 * float(((y - y.mean()) ** 2).sum()) + 1e-300
    cost = lambda o: scale * np.log(max(o[1], floor)) + evidence * len(o[0])
    first = weights(y)
    bends = within(y, first, shortest, min(Lines(y, shortest, time=time, w=first).path(), key=cost)[0], cost)
    w, kept = trust(y, bends, first)
    if (w == first).all():
        return bends
    # the steep phases stay where they are; what follows or precedes them is looked for again without their error
    return within(y, w, shortest, min(Lines(y, shortest, time=time, w=w).path(kept), key=cost)[0], cost)


def within(score, w, shortest, bends, cost):
    """Drop or move bends (up to 3 checkpoints at a time) for as long as that helps a fit that would leave the observed scores."""
    free = np.linalg.lstsq((d := fit(score, bends, w)[2]) * w[:, None], score * w, rcond=None)[0]
    margin = .01 * np.ptp(score)
    if free.min() >= score.min() - margin and free.max() <= score.max() + margin:
        return bends
    price = lambda b: cost((b, float((((score - fit(score, b, w)[1]) * w) ** 2).sum())))
    valid = lambda b: all(q - p >= shortest for p, q in zip([0, *b], [*b, len(score) - 1]))
    best = price(bends)
    while True:
        tries = [bends[:i] + bends[i + 1:] for i in range(len(bends))]
        tries += [bends[:i] + [b + k] + bends[i + 1:] for i, b in enumerate(bends) for k in (-3, -2, -1, 1, 2, 3)]
        now, new = min(((price(b), b) for b in tries if valid(b)), default=(np.inf, None))
        if now >= best - 1e-9:
            return bends
        best, bends = now, new


def refits(score, draws=40, keep=.9, **options):
    """Bends found again on random 90% subsets of the checkpoints, as indices of the full curve; one list per draw."""
    score, rng, out = np.asarray(score, float), np.random.default_rng(0), []
    for _ in range(draws):
        kept = np.sort(rng.choice(len(score), int(keep * len(score)), replace=False))
        out.append([int(kept[b]) for b in find_bends(score[kept], **options)])
    return out


def support(bends, again, near=2):
    """Share of `again` (from refits) with a bend within `near` checkpoints of each bend."""
    return [float(np.mean([any(abs(k - b) <= near for k in found) for found in again])) for b in bends]


def fate(bends, again, near=2):
    """For each bend, the shares of refits where it returns, where another bend takes its place between the
    neighbouring cuts (moves), and where there is none (vanishes)."""
    out = []
    for i, b in enumerate(bends):
        low = bends[i - 1] + near if i else 0
        high = bends[i + 1] - near if i + 1 < len(bends) else np.inf
        same = np.array([any(abs(k - b) <= near for k in found) for found in again])
        other = np.array([any(low < k < high for k in found) for found in again]) & ~same
        out.append(dict(returns=float(same.mean()), moves=float(other.mean()), vanishes=float((~same & ~other).mean())))
    return out


def landings(bends, i, again, near=2):
    """Where bend i lands: in each refit, the bend closest to it, if any lies between the neighbouring cuts."""
    low = bends[i - 1] + near if i else -1
    high = bends[i + 1] - near if i + 1 < len(bends) else np.inf
    inside = ([k for k in found if low < k < high or abs(k - bends[i]) <= near] for found in again)
    return [min(found, key=lambda k: abs(k - bends[i])) for found in inside if found]


def transitions(bends, again, firm=.8):
    """What to do with every cut: [dict(at, kind, first, end)], with kind
    firm (returns in at least `firm` of the refits): used as it is, first = end = at;
    zone (a bend is there in at least `firm`, but it moves): first to end is the shortest stretch with `firm` of the landings;
    merged (anything else): ignored. Zones that overlap are separated if most refits put a bend in both places; otherwise
    they become one."""
    out = []
    for i, (b, f) in enumerate(zip(bends, fate(bends, again))):
        kind = "firm" if f["returns"] >= firm else "zone" if f["returns"] + f["moves"] >= firm else "merged"
        first, end = shortest_with(landings(bends, i, again), firm) if kind == "zone" else (b, b)
        last = next((c for c in reversed(out) if c["kind"] != "merged"), None)
        overlap = kind == "zone" and last and last["kind"] == "zone" and first <= last["end"]
        apart = overlap and "also" not in last and separate(bends, bends.index(last["at"]), i, again, firm)
        if apart:
            last["first"], last["end"], first, end = apart
        if overlap and not apart:
            last["end"], last["also"] = max(last["end"], int(end)), [*last.get("also", []), b]
        else:
            out.append(dict(at=b, kind=kind, first=int(first), end=int(end)))
    used = [c for c in out if c["kind"] != "merged"]
    for before, c in zip(used, used[1:]):  # a phase has at least SHORTEST checkpoints, so a zone cannot begin earlier
        c["first"] = min(max(c["first"], before["end"] + SHORTEST), c["end"])
    return out


def shortest_with(places, share):
    """(first, end) of the shortest stretch that holds `share` of the places."""
    x = np.sort(places)
    k = int(np.ceil(share * len(x) - 1e-9))
    i = int((x[k - 1:] - x[:len(x) - k + 1]).argmin())
    return int(x[i]), int(x[i + k - 1])


def separate(bends, i, j, again, firm):
    """(first, end, first, end) of the zones of bends i and j from the refits with a bend for each, or None if at most half
    of the refits have both, or if fewer than 5 checkpoints would be left between the zones."""
    low, high = bends[i - 1] if i else -1, bends[j + 1] if j + 1 < len(bends) else np.inf
    pairs = []
    for found in again:
        k = sorted({b for b in found if low < b < high})
        if len(k) > 1:
            pairs.append(min(((p, q) for p in k for q in k if p < q), key=lambda v: abs(v[0] - bends[i]) + abs(v[1] - bends[j])))
    if 2 * len(pairs) <= len(again):
        return None
    (a, c), (b, d) = (shortest_with(v, firm) for v in zip(*pairs))
    return (a, c, b, d) if c + 5 <= b else None


def stretches(cuts, n):
    """[(first, end)] checkpoints of the phases left between the firm cuts and zones, both ends included."""
    used = [c for c in cuts if c["kind"] != "merged"]
    return list(zip([0, *(c["end"] for c in used)], [*(c["first"] for c in used), n - 1]))


def describe(score, bends, alpha=.01, small=SMALL):  # flat stretches are called rising or falling in about 5% of simulated cases
    """One dict per phase: first and end checkpoint, direction, fitted gain, gain per checkpoint; and the fitted curve.
    Flat means not significant, or less than `small` of the fitted range."""
    y, n = without_dips(np.asarray(score, float)), len(score)
    bends = [int(b) for b in bends]
    w, edges = trust(y, bends, weights(y))[0], [0, *bends, n - 1]
    values, line, design = fit(y, bends, w)
    noise = ((w * (y - line)) ** 2).sum() / (n - design.shape[1]) * inflation(y)
    spread = np.linalg.inv((design * w[:, None]).T @ (design * w[:, None])) * noise
    size, long = np.ptp(line), np.diff(edges)
    slopes = np.diff(values) / long
    errors = [np.sqrt(max(spread[i, i] + spread[i + 1, i + 1] - 2 * spread[i, i + 1], 0)) / k for i, k in enumerate(long)]
    out = []
    for a, b, slope, error in zip(edges, edges[1:], slopes, errors):
        clear = abs(slope) > norm.ppf(1 - alpha / 2) * error and abs(slope) > 1e-12 and abs(slope * (b - a)) >= small * size
        out.append(dict(first=a, end=b, direction=("rising" if slope > 0 else "falling") if clear else "flat",
                        gain=float(slope * (b - a)), rate=float(slope), checkpoints=b - a + (b == n - 1)))
    return out, line


def phases(steps, score, flat=FLAT, **options):
    """{bends, parts, line, kind, start, baseline, threshold, median_after, rise, strong}.

    bends and parts come from the curve alone. kind is a label added afterwards: learned when the median score from the
    first rising phase on, and the final score, are above the upper limit of the checkpoints up to step `flat`;
    not kept when they are not; no rise when no phase rises."""
    steps, score = np.asarray(steps), np.asarray(score, float)
    if not np.isfinite(score).all():
        raise ValueError("Drop undefined checkpoints first")
    early = score[steps <= flat]
    if len(early) < 3:
        raise ValueError("At least three early checkpoints are needed")
    bends = find_bends(score, **options)
    parts, line = describe(score, bends)
    out = dict(bends=bends, parts=parts, line=line, kind="no rise", start=None, baseline=float(early.mean()),
               threshold=upper_limit(early), median_after=None, rise=None, strong=False)
    start = next((p["first"] for p in parts if p["direction"] == "rising"), None)
    if start is not None:
        median = float(np.median(score[start:]))
        learned = min(median, float(np.median(score[-LAST:]))) > out["threshold"]
        out.update(start=start, median_after=median, rise=median - out["baseline"], kind="learned" if learned else "not kept",
                   strong=learned and median - out["baseline"] >= STRONG)
    return out
