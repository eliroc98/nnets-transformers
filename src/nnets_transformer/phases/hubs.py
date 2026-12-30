"""Do the same components stay hubs? Hubs of a checkpoint are the components down to the elbow of the ranked centrality, as in the
hub metrics of the graph tabs; the components strictly above the 95th percentile are the stricter check.

Definitions, fixed before the first results (29 December 2026):
- overlap of two phases: Jaccard similarity of the hubs of one checkpoint of each, averaged over all pairs; inside a phase over pairs
  of different checkpoints. Checkpoints without hubs (all values tied) are left out.
- chance: the layers of one of the two sides are shuffled within every component type, so only the types are kept.
- kept: (between - chance) / (mean inside the two phases - chance). 1: the hubs change no more than inside a phase; 0: only their types stay.
- final hubs: hubs in at least half of the last 20 checkpoints; `found` is the share of them that are hubs at a checkpoint.
- with active vertices only, `on` says which components have an edge at each checkpoint, and chance moves a hub only to one of those.
- control: the same with the phases of another task of the same model."""
import numpy as np

from nnets_transformer.analysis.longitudinal import ELBOW_QUANTILE, hub_set

from .graph import own

LAST, OFTEN, DRAWS = 20, .5, 50


def site(component):
    """(layer, type) of a component name; the embedding is in layer -1."""
    parts = component.split(".")
    return (int(parts[1]), ".".join(parts[2:]).replace("hook_", "")) if parts[0] == "blocks" else (-1, "embed")


def members(rows, steps, quantile=ELBOW_QUANTILE, positive=False):
    """(checkpoints x components) of whether each is a hub, and the component names, for one centrality.
    `positive`: a component with centrality 0 is never a hub (above a percentile it cannot be one)."""
    wide = rows.pivot(index="step", columns="component", values="value").reindex(steps)
    if quantile == ELBOW_QUANTILE:
        sets = [hub_set(row, quantile, positive) for _, row in wide.iterrows()]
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


def present(rows, steps):
    """(checkpoints x components) of whether each is a vertex; components in the order of `members`."""
    return rows.pivot(index="step", columns="component", values="value").reindex(steps).notna().to_numpy()


def shuffled(types, rng, on=True):
    """Order of the components with the layers of every type shuffled, among those that are `on`."""
    order = np.arange(len(types))
    for t in np.unique(types):
        at = np.flatnonzero((types == t) & on)
        order[at] = rng.permutation(at)
    return order


def moves(types, on):
    """For each distinct vertex set: its checkpoints, and the components of every type that are vertices. Used by `moved`."""
    kinds, which = np.unique(on, axis=0, return_inverse=True)
    each = [types == t for t in np.unique(types)]
    return [(np.flatnonzero(which.ravel() == i), [np.flatnonzero(t & vertices) for t in each]) for i, vertices in enumerate(kinds)]


def moved(b, types, rng, on=None, plan=None):
    """Hubs `b` with the layers of every type shuffled; checkpoints with the same vertices share one order.
    `plan`: result of `moves`, to avoid computing it for every draw."""
    if on is None:
        return b[:, shuffled(types, rng)]
    out = np.empty_like(b)
    for rows, members_ in moves(types, on) if plan is None else plan:
        order = np.arange(len(types))
        for at in members_:
            order[at] = rng.permutation(at)
        out[rows] = b[np.ix_(rows, order)]
    return out


def by_chance(a, b, types, rng, draws=DRAWS, on=None):
    plan = None if on is None else moves(types, on)
    return average(np.array([average(jaccard(a, moved(b, types, rng, on, plan))) for _ in range(draws)]))


def between(hub, types, phases, labels, rng, on=None):
    """One row per pair of phases (i before j) of one setting and centrality."""
    parts, rows = [hub[own(a, b, len(hub) - 1)] for a, b in phases], []
    within = [inside(p) for p in parts]
    here = [None if on is None else on[own(a, b, len(hub) - 1)] for a, b in phases]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            rows.append(dict(i=i, j=j, a=labels[i], b=labels[j], between=average(jaccard(parts[i], parts[j])), inside=np.mean([within[i], within[j]]),
                             chance=by_chance(parts[i], parts[j], types, rng, on=here[j])))
    return rows


def final(hub, types, on=None):
    """Per checkpoint the share of the final hubs that are hubs, the same expected if only types were kept, and the number of final hubs.
    With active vertices only, the first two are missing at checkpoints without hubs."""
    last = hub[-LAST:].mean(0) >= OFTEN
    if not last.any():
        return np.full(len(hub), np.nan), np.full(len(hub), np.nan), 0
    some = np.where(hub.any(1) | (on is None), 1., np.nan)
    on = np.ones(hub.shape, bool) if on is None else on
    share = {t: hub[:, types == t].sum(1) / np.maximum(on[:, types == t].sum(1), 1) for t in np.unique(types)}  # chance that a vertex of the type is a hub
    return some * hub[:, last].mean(1), some * np.mean([share[types[c]] * on[:, c] for c in np.flatnonzero(last)], 0), int(last.sum())
