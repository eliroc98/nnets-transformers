"""Do the same components stay hubs? Hubs of a checkpoint are the components down to the elbow of the ranked centrality, as in the
hub metrics of the graph tabs; the components strictly above the 95th percentile are the stricter check.

Definitions, fixed before the first results (29 December 2026):
- overlap of two phases: Jaccard similarity of the hubs of one checkpoint of each, averaged over all pairs; inside a phase over pairs
  of different checkpoints. Checkpoints without hubs (all values tied) are left out.
- chance: the layers of one of the two sides are shuffled within every component type, so only the types are kept.
- kept: (between - chance) / (mean inside the two phases - chance). 1: the hubs change no more than inside a phase; 0: only their types stay.
- final hubs: hubs in at least half of the last 20 checkpoints; `found` is the share of them that are hubs at a checkpoint.
- control: the same with the phases of another task of the same model."""
import numpy as np

from nnets_transformer.analysis.longitudinal import ELBOW_QUANTILE, hub_set

from .graph import own

LAST, OFTEN, DRAWS = 20, .5, 50


def site(component):
    """(layer, type) of a component name; the embedding is in layer -1."""
    parts = component.split(".")
    return (int(parts[1]), ".".join(parts[2:]).replace("hook_", "")) if parts[0] == "blocks" else (-1, "embed")


def members(rows, steps, quantile=ELBOW_QUANTILE):
    """(checkpoints x components) of whether each is a hub, and the component names, for one centrality."""
    wide = rows.pivot(index="step", columns="component", values="value").reindex(steps)
    if quantile == ELBOW_QUANTILE:
        sets = [hub_set(row, quantile) for _, row in wide.iterrows()]
        return np.array([[c in s for c in wide.columns] for s in sets]), list(wide.columns)
    return wide.gt(wide.quantile(quantile, axis=1, interpolation="linear"), axis=0).to_numpy(), list(wide.columns)


def jaccard(a, b):
    """(rows of a) x (rows of b) Jaccard similarities; nan where one side has no hubs."""
    a, b = a.astype(float), b.astype(float)
    both, one, two = a @ b.T, a.sum(1)[:, None], b.sum(1)[None]
    return np.where((one > 0) & (two > 0), both / np.maximum(one + two - both, 1), np.nan)


def average(values):
    values = values[np.isfinite(values)]
    return values.mean() if len(values) else np.nan


def inside(a):
    j = jaccard(a, a)
    return average(j[np.triu_indices(len(j), 1)])


def shuffled(types, rng):
    """Order of the components with the layers of every type shuffled."""
    order = np.arange(len(types))
    for t in np.unique(types):
        at = np.flatnonzero(types == t)
        order[at] = rng.permutation(at)
    return order


def by_chance(a, b, types, rng, draws=DRAWS):
    return average(np.array([average(jaccard(a, b[:, shuffled(types, rng)])) for _ in range(draws)]))


def between(hub, types, phases, labels, rng):
    """One row per pair of phases (i before j) of one setting and centrality."""
    parts, rows = [hub[own(a, b, len(hub) - 1)] for a, b in phases], []
    within = [inside(p) for p in parts]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            rows.append(dict(i=i, j=j, a=labels[i], b=labels[j], between=average(jaccard(parts[i], parts[j])), inside=np.mean([within[i], within[j]]),
                             chance=by_chance(parts[i], parts[j], types, rng)))
    return rows


def final(hub, types):
    """Per checkpoint the share of the final hubs that are hubs, the same expected if only types were kept, and the number of final hubs."""
    last = hub[-LAST:].mean(0) >= OFTEN
    if not last.any():
        return np.full(len(hub), np.nan), np.full(len(hub), np.nan), 0
    share = {t: hub[:, types == t].mean(1) for t in np.unique(types)}  # chance that a component of the type is a hub
    return hub[:, last].mean(1), np.mean([share[t] for t in types[last]], 0), int(last.sum())
