"""Shared CPU role definitions; no inherited historical phase boundaries."""
import math
import numpy as np
import pandas as pd


# Sentinel "quantile" marking the parameter-free elbow top-k hub definition in the feature tables.
ELBOW_QUANTILE = -1.0
ZERO = 1e-15  # centralities up to this are rounding errors of 0


def upper_tail(values, quantile=.95):
    """Strictly above a linear quantile; ties at the threshold are excluded."""
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0,1]")
    series = pd.Series(values, dtype=float).dropna()
    if series.empty:
        return set()
    return set(series.index[series > series.quantile(quantile, interpolation="linear")])


def hub_set(values, quantile=.95, positive=False):
    """Upper-tail hub set under either definition.

    A real quantile in [0,1] selects the components strictly above that linear quantile; the
    `ELBOW_QUANTILE` sentinel instead takes the elbow top-k — the k components down to the scree
    elbow (parameter-free). The elbow set spans the whole trajectory while a genuine hub tail exists,
    but a flat distribution has no hub structure: when every value is (near-)identical — e.g.
    betweenness is 0 for all components under mean-pos ablation — the elbow is undefined, and the
    scree curve's farthest-from-chord point degenerates to index 0, which would otherwise report the
    first-sorting component (usually hook_embed) as a spurious hub. We return an empty set there, as
    the quantile cut already does for ties, so no node is invented from a tie.

    With `positive`, a component whose centrality is 0 is never a hub: the elbow is found as usual and hubs of value 0 are then
    dropped. When few components have a positive value the elbow falls on the first 0, which only the order of the rows selects."""
    series = pd.Series(values, dtype=float).dropna()
    if series.empty:
        return set()
    if quantile == ELBOW_QUANTILE:
        order = series.sort_values(ascending=False)
        arr = order.to_numpy()
        spread = float(arr[0] - arr[-1])
        if spread <= 1e-12 * (abs(float(arr[0])) + 1.0):  # no variation -> no hub tail
            return set()
        knee = elbow_index(arr)
        chosen = set(order.index[:max(1, (knee + 1) if knee is not None else 1)])
    else:
        chosen = upper_tail(series, quantile)
    return chosen & set(series.index[series > ZERO]) if positive else chosen


def jaccard(first, second):
    union = first | second
    return len(first & second) / len(union) if union else None


def role_dynamics(components, quantile=.95):
    """Membership, turnover and final-set convergence per compatible graph key."""
    rows = []
    keys = ["run_id", "threshold", "resolution", "graph_version", "metric"]
    for key, group in components.groupby(keys, dropna=False):
        steps = sorted(group.step.unique())
        sets = {step: hub_set(group[group.step == step].set_index("component").value, quantile) for step in steps}
        tie_policy = "elbow_topk" if quantile == ELBOW_QUANTILE else "strict_above_linear_quantile"
        previous = None
        for step in steps:
            selected = sets[step]
            rows.append(dict(zip(keys, key)) | {"step": int(step), "members": sorted(selected),
                "size": len(selected), "churn": None if previous is None else
                    (1-jaccard(previous, selected) if previous | selected else None),
                "final_jaccard": jaccard(selected, sets[steps[-1]]), "quantile": quantile,
                "tie_policy": tie_policy})
            previous = selected
    return pd.DataFrame(rows)


def set_dynamics(sets):
    """{step: (churn, final_jaccard)} of {step: hub set}, defined as in role_dynamics."""
    out, previous = {}, None
    final = sets[max(sets)] if sets else set()
    for step in sorted(sets):
        selected = sets[step]
        overlap = None if previous is None else jaccard(previous, selected)
        out[step] = (None if overlap is None else 1 - overlap, jaccard(selected, final))
        previous = selected
    return out


def checkpoint_similarity(components, metric, quantile=.95):
    subset = components[components.metric == metric]
    sets = {step: upper_tail(group.set_index("component").value, quantile) for step, group in subset.groupby("step")}
    steps = sorted(sets)
    return steps, [[jaccard(sets[a], sets[b]) for b in steps] for a in steps]


def gini(values):
    """Gini concentration in [0,1] of a centrality distribution; 0 when empty/constant/all-zero.

    Measures how unequally influence is spread across components (a hub-heavy graph is high).
    Negatives are shifted up so closeness-style metrics remain well defined.
    """
    x = np.asarray(values, dtype=float)
    x = np.sort(x[~np.isnan(x)])
    if x.size == 0:
        return 0.0
    if x[0] < 0:
        x = x - x[0]
    total = x.sum()
    if total == 0:
        return 0.0
    index = np.arange(1, x.size + 1)
    return float((2 * np.sum(index * x) / (x.size * total)) - (x.size + 1) / x.size)


def topk_share(values, k=5):
    """Fraction of total centrality mass held by the top-k components; 0 when empty/all-zero."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    total = x.sum()
    if x.size == 0 or total == 0:
        return 0.0
    return float(np.sort(x)[-min(k, x.size):].sum() / total)


def elbow_index(values):
    """Index of the 'elbow' in a descending curve: the point farthest from the chord joining
    its first and last values (a parameter-free hub-size suggestion). None for < 3 points."""
    y = np.sort(np.asarray(values, dtype=float))[::-1]
    y = y[~np.isnan(y)]
    if y.size < 3:
        return None
    x = np.arange(y.size)
    x0, x1, y0, y1 = x[0], x[-1], y[0], y[-1]
    denominator = math.hypot(y1 - y0, x1 - x0) or 1.0
    distance = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / denominator
    return int(np.argmax(distance))


def role_dynamics_grid(components, quantiles=(.90, .95, .99)):
    """Role dynamics stacked over several upper-tail quantiles for robustness views."""
    return pd.concat([role_dynamics(components, q) for q in quantiles], ignore_index=True)


def hub_composition(components, inventory, quantile=.95, type_column="site"):
    """Per-step fraction of upper-tail hub members of each component type.

    Answers "which kinds of components (attn.q/k/v/z, mlp, embed, logit) dominate the hubs,
    and does that mix shift across training" independent of task/size.
    """
    types = inventory.drop_duplicates("component").set_index("component")[type_column]
    rows, keys = [], ["run_id", "threshold", "resolution", "graph_version", "metric"]
    for key, group in components.groupby(keys, dropna=False):
        for step, chunk in group.groupby("step"):
            members = hub_set(chunk.set_index("component").value, quantile)
            if not members:
                continue
            counts = types.reindex(sorted(members)).value_counts(dropna=False)
            total = int(counts.sum())
            for site, count in counts.items():
                rows.append(dict(zip(keys, key)) | {"step": int(step), "quantile": quantile,
                    "type": site, "count": int(count), "fraction": int(count) / total})
    return pd.DataFrame(rows)
