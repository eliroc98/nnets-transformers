"""What each graph metric would be by chance: the same nodes, the same number of edges and the same strengths, placed at random on
the connections the architecture allows. Real value / chance value does not follow model size by construction."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from nnets_transformer.analysis.graphs import Component, admissible
from nnets_transformer.analysis.vertices import check, compact
from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository

from . import data

THRESHOLDS = [.95, .9, .85, .8, .7]
WITHIN = ["hook_embed", "attn.q", "attn.k", "attn.v", "attn.rot_q", "attn.rot_k", "attn.z", "mlp.post"]  # order of computation
METRICS = ["betweenness (mean)", "closeness_in (mean)", "closeness_out (mean)", "closeness_in (median)", "closeness_out (median)",
           "in_strength (median)", "out_strength (median)", "pagerank (median)"]


def closeness(distance):
    """Per column, as in NetworkX: reachable share x reachable / total distance."""
    reach = np.isfinite(distance)
    count, total = reach.sum(0) - 1, np.where(reach, distance, 0).sum(0)
    return np.divide(count * count, total * (len(distance) - 1), out=np.zeros(len(distance)), where=total > 0)


def measure(source, target, strength, n, damping=.85, vertices="all"):
    """METRICS of one graph whose nodes are numbered in order of computation (every edge goes to a higher number).
    `vertices`: over all n nodes, or only over the "active" ones, which have an edge."""
    if check(vertices):
        source, target, n = compact(source, target)
    distance, before = dijkstra(csr_matrix((1 / (strength + 1e-8), (source, target)), (n, n)), return_predecessors=True)
    passing, rows = np.zeros((n, n)), np.arange(n)
    for v in range(n - 1, 0, -1):  # shortest paths of every source, from the last node back
        at = before[:, v] >= 0
        passing[rows[at], before[at, v]] += 1 + passing[at, v]
    np.fill_diagonal(passing, 0)
    into, out = np.bincount(target, strength, n), np.bincount(source, strength, n)
    move = np.zeros((n, n))
    move[target, source] = strength / out[source]
    move[:, out == 0] = 1 / n
    rank = np.linalg.solve(np.eye(n) - damping * move, np.full(n, (1 - damping) / n))
    near, far = closeness(distance), closeness(distance.T)
    return np.array([passing.sum(0).mean() / max((n - 1) * (n - 2), 1), near.mean(), far.mean(), np.median(near), np.median(far), np.median(into), np.median(out), np.median(rank)])


def allowed(names):
    """(nodes in order of computation, sources, targets) of every connection the architecture allows."""
    parts = [Component.parse(v, max(1, (len(names) - 1) // 7)) for v in names]
    parts = sorted(parts, key=lambda c: (c.layer, WITHIN.index(c.site)))
    pairs = np.array([(i, j) for i, a in enumerate(parts) for j, b in enumerate(parts) if i != j and admissible(a, b, "parallel")])
    if (pairs[:, 0] > pairs[:, 1]).any():
        raise ValueError("Nodes are not in order of computation")
    return [c.id for c in parts], pairs[:, 0], pairs[:, 1]


def setting(job, exports, thresholds, draws, every=1, vertices="all"):
    """Chance and own value of every metric at every checkpoint of one setting. The random graphs are the same for both choices of
    `vertices`; each is then measured over its own nodes."""
    export, trajectory, task, model, steps, nodes = job
    repository = Repository([exports])
    edges = repository.select(export, "edges", trajectory, columns=["step", "source", "target", "strength"], threshold=max(thresholds))
    edges = edges[edges.step.isin(steps[::every])].drop_duplicates(["step", "source", "target"])
    names, source, target = allowed(nodes)
    place, n, rng, rows = {v: i for i, v in enumerate(names)}, len(names), np.random.default_rng(0), []
    for step, e in edges.groupby("step"):
        a, b, w = e.source.map(place).to_numpy(), e.target.map(place).to_numpy(), e.strength.to_numpy()
        for h in thresholds:
            on = 1 - w < h
            if not on.any():
                continue
            own, k = measure(a[on], b[on], w[on], n, vertices=vertices), on.sum()
            random = []
            for _ in range(draws):
                at = rng.choice(len(source), k, replace=False)
                random.append(measure(source[at], target[at], rng.permutation(w[on]), n, vertices=vertices))
            rows += [dict(task=task, model=model, threshold=h, step=int(step), edges=int(k), metric=m, own=o, chance=c, spread=s)
                     for m, o, c, s in zip(METRICS, own, np.mean(random, 0), np.std(random, 0))]
    return pd.DataFrame(rows)


def results(exports, settings, thresholds=THRESHOLDS, draws=10, workers=6, every=1, replacement=data.REPLACEMENT, vertices="all"):
    repository = Repository([str(exports)])
    steps = {(s["task"], s["model"]): s["frame"].step.tolist() for s in settings}
    read = lambda export, trajectory: sorted(repository.select(export, "components", trajectory, threshold=.9, metric="pagerank", step=0).component.unique())
    jobs = [(row.export_id, trajectory, row.task, row.model.split("/")[-1], steps[row.task, row.model.split("/")[-1]], names)
            for row, trajectory, names in rq._each_setting(repository, replacement, read) if (row.task, row.model.split("/")[-1]) in steps]
    jobs.sort(key=lambda j: -len(j[-1]))  # the largest models first
    with ProcessPoolExecutor(workers) as pool:
        return pd.concat(pool.map(partial(setting, exports=str(exports), thresholds=thresholds, draws=draws, every=every, vertices=vertices), jobs), ignore_index=True)
