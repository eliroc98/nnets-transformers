"""Which components count as vertices of a network: "all" of them, or only the "active" ones, with at least one edge.

Saved centralities were computed with every component. Components without edges lie on no path, so the values of the active ones
follow by rescaling. The others become missing, not zero: every mean, median, ranking and hub set then leaves them out."""
import numpy as np
import pandas as pd

VERTICES = ("all", "active")


def check(vertices):
    if vertices not in VERTICES:
        raise ValueError(f"vertices must be one of {VERTICES}: {vertices!r}")
    return vertices == "active"


def compact(source, target):
    """(source, target, number) with only the vertices that have an edge, renumbered in the same order."""
    kept, place = np.unique(np.concatenate([source, target]), return_inverse=True)
    return place[:len(source)], place[len(source):], len(kept)


def lowest_similarity(edges):
    """Per step and component the lowest similarity over its edges, from the edge table at the highest threshold.

    Read it without a threshold filter: at threshold 1 every measured pair is an edge, even one of similarity 1 and weight 0."""
    ends = [edges.groupby(["step", end], observed=True).similarity.min().rename_axis(["step", "component"]) for end in ("source", "target")]
    return pd.concat(ends).groupby(level=[0, 1]).min()


def active(components, lowest):
    """For each row (step, component, threshold) whether the component has an edge: similarity < threshold, or any edge at threshold 1."""
    low = lowest.reindex(pd.MultiIndex.from_frame(components[["step", "component"]])).to_numpy()
    threshold = components.threshold.to_numpy(float)
    return np.isfinite(low) & ((low < threshold) | (threshold >= 1))


def restrict(components, on):
    """The components table over active vertices: values of the others missing, saved centralities rescaled to the number of active ones.

    Keeps every row and its order, so ties between hubs are broken as before. `on`: one boolean per row."""
    keys = [components[k] for k in ("threshold", "metric", "step") if k in components]
    rows = components.assign(value=components.value.where(on))
    group = rows.value.groupby(keys, observed=True, sort=False)
    n, k = group.transform("size").to_numpy(float), group.transform("count").to_numpy(float)
    metric, value = rows.metric.to_numpy(), rows.value.to_numpy(float).copy()
    near, between, rank = np.isin(metric, ["closeness_in", "closeness_out"]), metric == "betweenness", metric == "pagerank"
    value[near] *= ((n - 1) / np.maximum(k - 1, 1))[near]
    value[between] *= ((n - 1) * (n - 2) / np.maximum((k - 1) * (k - 2), 1))[between]  # two vertices: no vertex in between, all 0
    total = group.transform("sum").to_numpy(float)
    value[rank] /= np.where(total > 0, total, np.nan)[rank]
    return rows.assign(value=value)
