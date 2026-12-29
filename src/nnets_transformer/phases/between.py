"""How alike are graphs in the same kind of phase, and in different kinds?

Model size changes the graph most, so only settings of the same size are compared (always different tasks). The extra distance
between two kinds is their distance minus the average distance inside each: 0 means that they cannot be told apart."""
import numpy as np
import pandas as pd

from .graph import GROUPS, KINDS, block, own, pooled, shape

TRANSITION = "Transition"


def distances(shapes, inside):
    """One row per pair of phases from different tasks of one size: kinds a <= b (indices) and the distance per metric group."""
    rows = []
    for model, items in shapes.items():
        for i, (task, kind, one) in enumerate(items):
            for other_task, other_kind, other in items[i + 1:]:
                if task != other_task:
                    apart = np.abs(one - other).mean(0)
                    rows.append((model, *sorted((KINDS.index(kind), KINDS.index(other_kind))), *(apart[at].mean() for at in inside.values())))
    return pd.DataFrame(rows, columns=["model", "a", "b", *inside])


def grid(pairs, group):
    """Kinds x kinds mean distance (nan where there is no pair)."""
    total, count = np.zeros((2, len(KINDS), len(KINDS)))
    np.add.at(total, (pairs.a, pairs.b), pairs[group])
    np.add.at(count, (pairs.a, pairs.b), 1)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return np.where(np.isnan(mean), mean.T, mean)


def extra(mean):
    inside = np.diag(mean)
    return mean - (inside[:, None] + inside[None]) / 2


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


def tables(metrics, names, found, labels, steps, unit, swaps=60, draws=500, seed=0):
    """(distances and extra distances per metric group and pair of kinds, components of all phases, share of variation in each).
    `swapped`: the extra distance when every task is given the phases of another task of the same model."""
    rng, use = np.random.default_rng(seed), np.isfinite(unit)
    inside = {g: np.array([g == GROUPS[0] or block(n) == g for n, u in zip(names, use) if u]) for g in GROUPS}
    models = list(dict.fromkeys(m for _, m in metrics))
    tasks = {m: [t for t, k in metrics if k == m] for m in models}

    def cut(task, phases_of, model):
        values, key = metrics[task, model][:, use] / unit[use], (phases_of, model)
        return [(task, kind, shape(v)[::4], at) for kind, v, at in pooled(values, found[key], labels[key])]

    every = {(m, t, u): cut(t, u, m) for m in models for t in tasks[m] for u in tasks[m]}
    real = {m: [v for t in tasks[m] for v in every[m, t, t]] for m in models}
    pairs = distances({m: [v[:3] for v in items] for m, items in real.items()}, inside)
    null = []
    for _ in range(swaps):
        given = {}
        for m in models:
            order = rng.permutation(len(tasks[m]))
            while len(order) > 1 and (order == np.arange(len(order))).any():
                order = rng.permutation(len(tasks[m]))
            given[m] = [v[:3] for t, i in zip(tasks[m], order) for v in every[m, t, tasks[m][i]]]
        other = distances(given, inside)
        null.append([extra(grid(other, g)) for g in GROUPS])
    by_model, again = {m: d for m, d in pairs.groupby("model")}, []
    for _ in range(draws):  # whole sizes are drawn again
        some = pd.concat([by_model[m] for m in rng.choice(list(by_model), len(by_model))])
        again.append([extra(grid(some, g)) for g in GROUPS])
    low, high = np.nanquantile(again, [.025, .975], axis=0)
    swapped, count, rows = np.nanmean(null, axis=0), pairs.groupby(["a", "b"]).size(), []
    for i, g in enumerate(GROUPS):
        mean = grid(pairs, g)
        apart = extra(mean)
        rows += [dict(group=g, a=KINDS[a], b=KINDS[b], distance=mean[a, b], extra=apart[a, b], low=low[i, a, b], high=high[i, a, b],
                      swapped=swapped[i, a, b], pairs=int(count.get((min(a, b), max(a, b)), 0))) for a in range(len(KINDS)) for b in range(len(KINDS))]
    points = [(m, *v) for m in models for v in real[m]]
    place, share = components(np.array([p[3] for p in points]))
    where = [", ".join(f"{steps[t, m][a]:,} to {steps[t, m][b]:,}" for a, b in at) for m, t, _, _, at in points]
    return pd.DataFrame(rows), pd.DataFrame(dict(kind=[p[2] for p in points], task=[p[1] for p in points], model=[p[0] for p in points],
                                                 steps=where, **{f"c{i + 1}": v for i, v in enumerate(place.T)})), share
