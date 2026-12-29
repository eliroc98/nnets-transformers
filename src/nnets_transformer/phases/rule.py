"""Phases of one score curve, found from the curve alone: no fixed number, order, direction or names.

A phase is a stretch with one steepness and one noise level. Connected straight lines are fitted to the whole curve, one per
phase, each phase with its own noise. A split into phases has one score: the error of every phase, given its own noise, added up,
plus a price per cut. The split with the lowest score is searched directly. Steepness keeps its sign, so a rise followed by a
fall is a change. Only then is each phase described (rising, falling or flat, and how fast) and the setting labelled as learned
or not."""
from math import log

import numpy as np
from scipy.stats import norm, t as student

RULE_VERSION = 8
PRICE = 3.       # price of a cut in units of log(number of checkpoints): it adds a position, a slope and a noise level (as in BIC)
NEAR = 3         # a phase's noise is averaged with the noise of its neighbourhood, which counts as this many checkpoints
QUIET = 3.       # a stretch counts as at most this many times quieter than usual, so that tiny drifts are not phases
SHORTEST = 3     # checkpoints between two bends
VISIBLE = 1.5    # a phase whose score changes by less than this many times the noise around its line is called flat
TINY = .02       # and so is one that changes by less than this share of the fitted range
LARGE = .1       # in phases under 5 checkpoints, a change of this share needs no significance test, which they cannot pass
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


class Split:
    """Scores of ways to split one curve into phases; lower is better."""

    def __init__(self, score, price=PRICE, shortest=SHORTEST, time=None):
        self.score, self.n, self.shortest = score, len(score), shortest
        self.time = np.arange(self.n, dtype=float) if time is None else np.asarray(time, float)
        noise = local_noise(score)
        self.noise = np.full(self.n, 1e-9) if noise is None else noise
        self.usual, self.inflation, self.price, self.known = np.median(self.noise), inflation(score), price * np.log(self.n), {}
        self.low, self.high, self.sums = float(score.min()), float(score.max()), {}

    def fit(self, bends):
        """(values at the first checkpoint, the bends and the last one; fitted curve; noise of each phase; design)"""
        knots, edges = [0, *bends, self.n - 1], [0, *bends, self.n]
        design = np.column_stack([np.interp(self.time, self.time[knots], row) for row in np.eye(len(knots))])
        w, around = 1 / self.noise, self.noise ** 2
        for _ in range(3):  # lines given the noise, noise given the lines
            left = design * w[:, None]
            square = left.T @ left
            values = np.linalg.solve(square + 1e-9 * np.trace(square) / len(square) * np.eye(len(square)), left.T @ (self.score * w))
            line = design @ np.clip(values, self.score.min(), self.score.max())
            rest = (self.score - line) ** 2
            own = np.array([np.sqrt((rest[a:b].sum() + NEAR * around[a:b].mean()) / (b - a + NEAR)) for a, b in zip(edges, edges[1:])])
            w = 1 / np.repeat(own, np.diff(edges))
        return np.clip(values, self.score.min(), self.score.max()), line, own, design

    def stretch(self, a, b):
        """Sums over checkpoints a to b (excluded) that are enough to fit a line between two values: with local weights, then
        without; and the mean local noise variance."""
        if (a, b) not in self.sums:
            t, y = self.time[a:b], self.score[a:b] - self.low
            right = (t - t[0]) / (self.time[min(b, self.n - 1)] - t[0])
            parts, around = np.stack([1 - right, right, y]), self.noise[a:b] ** 2
            local, plain = (parts / around) @ parts.T, parts @ parts.T
            self.sums[a, b] = [[float(m[i, j]) for i, j in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))] for m in (local, plain)] + [float(around.mean())]
        return self.sums[a, b]

    def noises(self, bends):
        """Noise of each phase: the same as in `fit`, from the stored sums."""
        edges = [0, *bends, self.n]
        parts = [self.stretch(a, b) for a, b in zip(edges, edges[1:])]
        k, top = len(parts), self.high - self.low
        use = [p[0] for p in parts]
        for _ in range(3):
            main, side, goal = [0.] * (k + 1), [q[1] for q in use], [0.] * (k + 1)
            for i, q in enumerate(use):
                main[i] += q[0]
                main[i + 1] += q[2]
                goal[i] += q[3]
                goal[i + 1] += q[4]
            ridge = 1e-9 * sum(main) / (k + 1)
            main = [m + ridge for m in main]
            for i in range(k):  # neighbouring values only: solved by one pass down and one up
                f = side[i] / main[i]
                main[i + 1] -= f * side[i]
                goal[i + 1] -= f * goal[i]
            values = [0.] * k + [goal[k] / main[k]]
            for i in range(k - 1, -1, -1):
                values[i] = (goal[i] - side[i] * values[i + 1]) / main[i]
            values = [min(max(v, 0.), top) for v in values]
            own = []
            for a, b, u, v, (_, q, around) in zip(edges, edges[1:], values, values[1:], parts):
                rest = u * u * q[0] + 2 * u * v * q[1] + v * v * q[2] - 2 * u * q[3] - 2 * v * q[4] + q[5]
                own.append((max(rest, 0.) + NEAR * around) / (b - a + NEAR))
            use = [[x / o for x in p[1]] for p, o in zip(parts, own)]
        return [o ** .5 for o in own]

    def error(self, bends):
        """Error of the whole split: over the phases, twice the checkpoints times the log of the phase's noise; neighbouring
        checkpoints that move together count less."""
        bends = tuple(bends)
        if bends not in self.known:
            edges = [0, *bends, self.n]
            self.known[bends] = 2 * sum((b - a) * log(o / self.usual) for a, b, o in zip(edges, edges[1:], self.noises(bends))) / self.inflation
        return self.known[bends]

    def total(self, bends):
        return self.error(bends) + self.price * len(bends)

    def allowed(self, bends):
        return all(b - a >= self.shortest for a, b in zip([0, *bends], [*bends, self.n - 1]))

    def improve(self, bends, same_number=False):
        """Move, drop or add one bend at a time for as long as the score falls."""
        bends = tuple(bends)
        while True:
            tries = [bends[:i] + (b + k,) + bends[i + 1:] for i, b in enumerate(bends) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]
            if not same_number:
                tries += [bends[:i] + bends[i + 1:] for i in range(len(bends))]
                if len(bends) < MOST:
                    tries += [tuple(sorted((*bends, b))) for b in range(self.shortest, self.n - self.shortest, 2) if b not in bends]
            best = min(filter(self.allowed, tries), key=self.total, default=bends)
            if self.total(best) >= self.total(bends) - 1e-9:
                return list(bends)
            bends = best


class Lines:
    """Connected lines through `score` by weighted least squares, for a growing number of bends: starting points for the search."""

    def __init__(self, score, shortest=SHORTEST, most=MOST, time=None):
        n = len(score)
        time = np.arange(n, dtype=float) if time is None else np.asarray(time, float)
        time = (time - time[0]) / (time[-1] - time[0])
        self.score, self.shortest, self.most, index = score - score.mean(), shortest, most, np.arange(n)
        self.line, self.hinges = np.column_stack([np.ones(n), time]), np.maximum(time[:, None] - time[None], 0)
        self.index, self.apart = index, index[None] - index[:, None] >= shortest
        w = weights(score)[:, None]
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

    def settle(self, bends, error):
        """Move one bend at a time while that improves the fit."""
        while True:
            before = error
            for b in list(bends):
                if b in bends:
                    moved, new = self.add([k for k in bends if k != b], 1)
                    if new < error * (1 - 1e-9):
                        bends, error = moved, new
            if error >= before * (1 - 1e-9):
                return bends, error

    def path(self):
        """[(bends, squared error)] for 0, 1, 2, ... bends."""
        out = [self.add([], 0)]
        while len(out) <= self.most:
            options = [self.add(out[-1][0], 1)] + ([self.add(out[-2][0], 2)] if len(out) > 1 else [])
            best = min(options, key=lambda o: o[1])
            if not np.isfinite(best[1]):
                break
            out.append(self.settle(*best))
        return out


def find_bends(score, price=PRICE, shortest=SHORTEST, dips=False, time=None):
    """Checkpoint indices of the bends in the split with the lowest score. `dips` keeps isolated outliers in the fit."""
    score = np.asarray(score, float)
    if np.ptp(score) <= 1e-12:
        return []
    y = score if dips else without_dips(score)
    split = Split(y, price, shortest, time)
    starts = [b for b, _ in Lines(y, shortest, most=8, time=time).path()]
    if split.allowed(starts[-1]):  # and the same without the narrowest phase
        starts += [starts[-1][:i] + starts[-1][i + 1:] for i in range(len(starts[-1]))]
    return min((split.improve(b) for b in starts), key=split.total)


def by_number(score, most=8):
    """[(bends, error, price)] of the best split found with 0, 1, 2, ... cuts."""
    y = without_dips(np.asarray(score, float))
    split = Split(y)
    found = split.improve(min((b for b, _ in Lines(y, most=most).path()), key=split.total))
    out = []
    for bends, _ in Lines(y, most=most).path():
        starts = [bends] + ([sorted((*out[-1][0], b)) for b in found if b not in out[-1][0]] if out else [])
        if out:  # the best way to add one cut to the split before
            more = [tuple(sorted((*out[-1][0], b))) for b in range(SHORTEST, len(y) - SHORTEST) if b not in out[-1][0]]
            starts += [list(b) for b in sorted(filter(split.allowed, more), key=split.error)[:3]]
        starts = [b for b in starts if split.allowed(b)] + ([found] if len(found) == len(bends) else [])
        best = min((split.improve(b, same_number=True) for b in starts), key=split.error)
        out.append((best, split.error(best), split.price * len(best)))
    return out


def refits(score, draws=40, keep=.9, shortest=SHORTEST - 1, **options):
    """Bends found again on random 90% subsets of the checkpoints, as indices of the full curve; one list per draw. Phases may be
    one checkpoint shorter than usual, because a phase of three often loses one here and could otherwise not be found again."""
    score, rng, out = np.asarray(score, float), np.random.default_rng(0), []
    for _ in range(draws):
        kept = np.sort(rng.choice(len(score), int(keep * len(score)), replace=False))
        out.append([int(kept[b]) for b in find_bends(score[kept], shortest=shortest, **options)])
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


def describe(score, bends, alpha=.01, visible=VISIBLE):  # flat stretches are called rising or falling in about 5% of simulated cases
    """One dict per phase: first and end checkpoint, direction, fitted gain, gain per checkpoint, noise; and the fitted curve.
    Flat means that the change is not significant (unless LARGE), below `visible` times the noise in the phase, or TINY."""
    y, n = without_dips(np.asarray(score, float)), len(score)
    bends = [int(b) for b in bends]
    split, edges = Split(y), [0, *bends, n - 1]
    values, line, noise, design = split.fit(bends)
    left = design / np.repeat(noise, np.diff([0, *bends, n]))[:, None]
    spread = np.linalg.inv(left.T @ left) * split.inflation
    size, long = np.ptp(line), np.diff(edges)
    slopes = np.diff(values) / long
    errors = [np.sqrt(max(spread[i, i] + spread[i + 1, i + 1] - 2 * spread[i, i + 1], 0)) / k for i, k in enumerate(long)]
    out = []
    for a, b, slope, error, own in zip(edges, edges[1:], slopes, errors, noise):
        clear = abs(slope) > norm.ppf(1 - alpha / 2) * error
        change = abs(slope * (b - a))
        clear = (clear or b - a < 5 and change >= LARGE * size) and abs(slope) > 1e-12 and change >= max(visible * own, TINY * size)
        out.append(dict(first=a, end=b, direction=("rising" if slope > 0 else "falling") if clear else "flat",
                        gain=float(slope * (b - a)), rate=float(slope), noise=float(own), checkpoints=b - a + (b == n - 1)))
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
