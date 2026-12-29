"""How alike are graphs in the same kind of phase, and in different kinds?

Pairs of phases are compared within one selection of settings: one setting, all sizes of a task, all tasks of a size, or all. Pairs
always come from different settings, except in a single setting. The extra distance between two kinds is their distance minus the
average distance inside each: 0 means that they cannot be told apart. Both are also given for every single metric; the average over
the metrics is the number for all metrics together."""
import numpy as np
import pandas as pd

from .graph import GROUPS, KINDS, block, own, pooled, shape

TRANSITION = "Transition"


def apart(shapes, inside):
    """(metric groups, phases, phases) distances between all phases."""
    shapes = np.array(shapes)
    each = np.array([np.abs(shapes - s).mean(1) for s in shapes])
    return np.array([each[:, :, at].mean(2) for at in inside.values()])


def grid(distance, kinds, use, weight=None):
    """(groups, kinds, kinds) mean distance over the pairs in `use`, nan where there is none, and the sum of their weights."""
    member = (np.asarray(kinds)[:, None] == np.arange(len(KINDS))) * (1. if weight is None else weight[:, None])
    count = member.T @ use @ member
    total = member.T @ (distance * use) @ member
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0), count


def extra(mean):
    inside = np.diagonal(mean, axis1=-2, axis2=-1)
    return mean - (inside[..., :, None] + inside[..., None, :]) / 2


def components(points, count=4):
    """(coordinates on the first `count` components, share of the variation each shows) that keep the distances between the points
    as well as possible (classical multidimensional scaling)."""
    apart = np.array([np.abs(points - p).mean((1, 2)) for p in points])
    middle = np.eye(len(apart)) - 1 / len(apart)
    size, axes = np.linalg.eigh(-.5 * middle @ apart ** 2 @ middle)
    first = np.arange(len(size))[::-1][:count]
    return axes[:, first] * np.sqrt(np.maximum(size[first], 0)), [float(v) for v in size[first] / size[size > 0].sum()]


def principal(values, count=4):
    """(coordinates of the rows on the first principal components, share of the variation each shows, weights of the columns).
    Every column gets unit variance; constant ones have weight 0."""
    size = values.std(0)
    use = size > 1e-12
    left, scale, right = np.linalg.svd((values[:, use] - values[:, use].mean(0)) / size[use], full_matrices=False)
    weights = np.zeros((count, values.shape[1]))
    weights[:, use] = right[:count]
    return (left * scale)[:, :count], [float(v) for v in (scale ** 2 / (scale ** 2).sum())[:count]], weights


def checkpoints(metrics, names, found, labels, steps, count=4):
    """(one row per checkpoint with its principal components, share of the variation each shows). Every checkpoint counts equally
    and every metric has unit variance; the kind of phase is only attached afterwards."""
    place, share, _ = principal(np.concatenate(list(metrics.values())), count)
    rows = []
    for (task, model), x in metrics.items():
        kind = np.full(len(x), TRANSITION, dtype=object)
        for (a, b), name in zip(found[task, model], labels[task, model]):
            kind[own(a, b, len(x) - 1)] = name
        rows.append(pd.DataFrame(dict(task=task, model=model, step=steps[task, model], kind=kind)))
    return pd.concat(rows, ignore_index=True).assign(**{f"c{i + 1}": v for i, v in enumerate(place.T)}), share


def selections(keys):
    """(aggregation, model, task, its settings) of everything the page can show; "" where all are taken."""
    models, tasks = (list(dict.fromkeys(k[i] for k in keys)) for i in (1, 0))
    yield from (("none", m, t, [(t, m)]) for t, m in keys)
    yield from (("sizes", "", t, [k for k in keys if k[0] == t]) for t in tasks)
    yield from (("tasks", m, "", [k for k in keys if k[1] == m]) for m in models)
    yield "both", "", "", list(keys)


def tables(metrics, names, found, labels, steps, unit, draws=300, seed=0):
    """(distances and extra distances per selection, metric group or single metric, and pair of kinds; components of all phases; share of variation in each).
    In a single setting a kind is compared with itself by its first and second half (nan below 4 checkpoints). `swapped`: the extra
    distance when every task is given the phases of another task of the same model, averaged over the other tasks.
    `shift`: how much higher a single metric is in kind b than in kind a. `low`, `high`: 95% interval from drawing whole sizes again, or tasks if there is one size."""
    rng, use = np.random.default_rng(seed), np.isfinite(unit)
    varying = [n for n, u in zip(names, use) if u]
    inside = {g: np.array([g == GROUPS[0] or block(n) == g for n in varying]) for g in GROUPS} | {n: np.array(varying) == n for n in varying}
    keys = list(metrics)
    tasks = {m: [t for t, k in keys if k == m] for m in dict.fromkeys(m for _, m in keys)}

    def phases(shift):
        """Every setting cut by the phases of the task `shift` places further on: (setting, kind, shape, halves, where) and distances."""
        items = []
        for task, model in keys:
            given = tasks[model][(tasks[model].index(task) + shift) % len(tasks[model])], model
            for kind, v, at in pooled(metrics[task, model][:, use] / unit[use], found[given], labels[given]):
                half = np.abs(shape(v[:len(v) // 2]) - shape(v[len(v) // 2:])).mean(0) if len(v) >= 4 else np.full(v.shape[1], np.nan)
                items.append(((task, model), KINDS.index(kind), shape(v)[::4], [half[at_].mean() for at_ in inside.values()], at))
        return items, apart([v[2] for v in items], inside)

    def compare(items, distance, chosen, weights=None):
        """Mean distances of one selection."""
        at = np.flatnonzero([v[0] in chosen for v in items])
        kinds, owner = np.array([items[i][1] for i in at]), np.array([chosen.index(items[i][0]) for i in at])
        d = distance[:, at[:, None], at]
        if len(chosen) > 1:
            pairs = (owner[:, None] != owner[None]).astype(float)
            return grid(d, kinds, pairs) if weights is None else [grid(d, kinds, pairs, w[owner])[0] for w in weights]
        d[:, np.arange(len(at)), np.arange(len(at))] = np.array([items[i][3] for i in at]).T
        known = np.isfinite(d[0])  # a phase too short to halve only leaves its own cell empty
        return grid(np.where(known, d, 0), kinds, known.astype(float))

    real = phases(0)
    others = [phases(k) for k in range(1, max(map(len, tasks.values())))]
    rows = []
    for how, model, task, chosen in selections(keys):
        mean, count = compare(*real, chosen)
        level = np.full((len(inside), len(KINDS)), np.nan)  # average value of each metric in each kind, in its unit
        for k in range(len(KINDS)):
            if (v := [i[2].mean(0) for i in real[0] if i[0] in chosen and i[1] == k]):
                level[len(GROUPS):, k] = np.mean(v, 0)
        more = extra(mean)
        swapped = np.array([extra(compare(*o, chosen)[0]) for o in others])
        have = np.isfinite(swapped).sum(0)
        swapped = np.divide(np.nansum(swapped, 0), have, out=np.full(mean.shape, np.nan), where=have > 0)
        low = high = np.full(mean.shape, np.nan)
        if len(chosen) > 1:
            unit_of = np.unique([k[0] if how == "tasks" else k[1] for k in chosen], return_inverse=True)[1]
            size = unit_of.max() + 1
            again = np.array(compare(*real, chosen, [np.bincount(rng.integers(size, size=size), minlength=size)[unit_of].astype(float) for _ in range(draws)]))
            again = np.array([extra(a) for a in again])
            low, high = (np.where(np.isfinite(again).mean(0) > .5, np.nanquantile(np.where(np.isfinite(again).any(0), again, 0), q, axis=0), np.nan) for q in (.025, .975))
        half = 1 + (np.eye(len(KINDS)) if len(chosen) > 1 else 0)  # pairs of one kind are counted twice
        rows += [dict(over=how, model=model, task=task, group=g, a=KINDS[a], b=KINDS[b], distance=mean[i, a, b], extra=more[i, a, b], low=low[i, a, b],
                      high=high[i, a, b], swapped=swapped[i, a, b], shift=level[i, b] - level[i, a], pairs=int(count[a, b] / half[a, b] if len(chosen) > 1 else count[a, b]))
                 for i, g in enumerate(inside) for a in range(len(KINDS)) for b in range(len(KINDS))]
    items = real[0]
    place, share = components(np.array([v[2] for v in items]))
    where = [", ".join(f"{steps[k][a]:,} to {steps[k][b]:,}" for a, b in at) for k, _, _, _, at in items]
    return pd.DataFrame(rows), pd.DataFrame(dict(kind=[KINDS[v[1]] for v in items], task=[v[0][0] for v in items], model=[v[0][1] for v in items],
                                                 steps=where, **{f"c{i + 1}": v for i, v in enumerate(place.T)})), share
