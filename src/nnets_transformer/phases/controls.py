"""Step 2: does a graph metric follow the learning of its own task, or training in general?

In every phase of a task's score, take the score's change and the metric's change in that task's graph, each minus the
average change of the same model's other tasks over the same checkpoints. This removes whatever changes in all tasks.
Then correlate the two over phases (ranks). Null: give every score the graph of another task, the same swap in every
model, because the ten models repeat the same five tasks. All 120 swaps are used, so the smallest p-value is 1/120."""
from itertools import permutations

import numpy as np
from scipy.stats import rankdata

EARLY = 8000  # phases that start before this step are also tested apart from later ones


def change(values, first, end):
    """Fitted change from checkpoint first to end; `values` is checkpoints x columns."""
    y = values[first:end + 1]
    t = np.arange(len(y)) - (len(y) - 1) / 2
    return t @ (y - y.mean(0)) / (t @ t) * (len(y) - 1)


def standard(values):
    spread = values.std(0)
    return (values - values.mean(0)) / np.where(spread > 1e-12, spread, np.inf)


def changes(models, tasks):
    """models: [{task: dict(steps, score, metrics (checkpoints x metrics), stretches)}]. One row per phase:
    (own task index, first step, own score change minus the others, metric changes: tasks x metrics)."""
    rows = []
    for model in models:
        steps = model[tasks[0]]["steps"]
        if any(not np.array_equal(steps, model[t]["steps"]) for t in tasks):
            raise ValueError("The tasks of a model need the same checkpoints")
        score = np.column_stack([standard(model[t]["score"][:, None]) for t in tasks])
        metrics = [standard(model[t]["metrics"]) for t in tasks]
        for own, task in enumerate(tasks):
            for a, b in model[task]["stretches"]:
                s = change(score, a, b)
                rows.append((own, steps[a], s[own] - np.delete(s, own).mean(), np.stack([change(m, a, b) for m in metrics])))
    return rows


def ranks(x):
    x = rankdata(x, axis=0) - (len(x) + 1) / 2
    size = np.sqrt((x ** 2).sum(0))
    return x / np.where(size > 0, size, np.inf)


def swap_test(rows, count):
    """dict(r, p, p_all): rank correlation per metric; p from task swaps (two-sided); p_all corrected over metrics."""
    own = np.array([r[0] for r in rows])
    score, moved = ranks(np.array([r[2] for r in rows])), np.stack([r[3] for r in rows])
    contrast = (moved * count - moved.sum(1, keepdims=True)) / (count - 1)
    each = np.arange(len(rows))
    out = np.array([score @ ranks(contrast[each, np.array(swap)[own]]) for swap in permutations(range(count))])
    size, top = np.abs(out), np.abs(out).max(1)
    return dict(r=out[0], p=(size >= size[0] - 1e-12).mean(0), p_all=(top[:, None] >= size[0] - 1e-12).mean(0))
