"""Step 3: the distribution of every graph metric in every phase, and whether sizes and tasks change alike.

Phases come from the score only (every firm or moving cut). For a metric and two phases: level is the median, overlap is how often a
value of the later phase exceeds one of the earlier (from -1, always lower, to 1, always higher), spread is the
standard deviation around the phase's own straight line."""
import glob
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from nnets_transformer.analysis.vertices import check

from . import data
from .rule import VISIBLE, describe, stretches

CENTRALITIES = ["betweenness", "closeness_in", "closeness_out", "in_strength", "out_strength", "pagerank"]
LEFT_OUT = {"density", "admissible_density", "betweenness (median)", "pagerank (mean)",  # duplicates; never vary
            "in_strength (mean)", "out_strength (mean)",  # equal to each other, and nearly the edges per node
            *(f"hub comp: {c}/hook_embed" for c in CENTRALITIES)}  # one embedding per model, so its share falls with size
BETWEENNESS_HUBS = ("hub churn: betweenness", "hub comp: betweenness/")  # many networks have no component with positive betweenness
CHANCE = "graph_chance.parquet"  # written by the chance command
SHORT_LEVEL, SHORT_SPREAD, SIDE, EVEN = 5, 10, 20, 1000


def block(name):
    return "Hub turnover" if "churn" in name else "Hub composition" if "comp" in name else "Topology"


def left_out(name, vertices="all"):
    """Whether a metric is not analysed. Over active vertices this includes turnover and composition of betweenness hubs."""
    return name in LEFT_OUT or check(vertices) and name.startswith(BETWEENNESS_HUBS)


def size_free(x, nodes, chance, vertices="all"):
    """Metrics that do not follow model size by construction: active nodes and edges per possible node, and every centrality divided
    by its value in random graphs with the same nodes, number of edges and strengths (`chance`: one column per metric, same rows).
    With "active" `vertices`, edges are counted per active node; the share of active nodes always needs all of them."""
    per = x["active_nodes"].where(x["active_nodes"] > 0, 1) if check(vertices) else nodes
    x = x.assign(active_nodes=x["active_nodes"] / nodes, num_edges=x["num_edges"] / per,
                 **{c: np.divide(x[c].to_numpy(), v, out=np.zeros(len(x)), where=v > 0) for c, v in ((c, chance[c].to_numpy()) for c in chance)})
    return x.rename(columns={"active_nodes": "node_fraction", "num_edges": "edges_per_node", **{c: c.replace(" (", " / chance (") for c in chance}})


def load(artifacts, settings, chance=None, replacement=data.REPLACEMENT, threshold=data.THRESHOLD, vertices="all", inputs=None):
    """({(task, model): metrics by checkpoint}, metric names), corrected by `size_free`. A component type that is never a hub counts as 0.
    `settings` must be loaded with the same replacement and threshold; `chance` is the file with their random networks.
    `inputs`: folder with the metrics by checkpoint over the same `vertices`, instead of the saved ones over all."""
    if check(vertices) and inputs is None:
        raise ValueError("The saved metrics are over all vertices: give the folder of those over active ones")
    raw, chance = {}, pd.read_parquet(chance or f"{artifacts}/phases-first-20261229/{CHANCE}")
    if "threshold" in chance:
        chance = chance[np.isclose(chance.threshold, threshold)]
    chance = chance.set_index(["task", "model", "step", "metric"]).chance.unstack()
    saved = ((f"{artifacts}/phases-20261228/inputs", (False,)), (f"{artifacts}/pythia-12b-clean-20261229/inputs", (True,)))
    for folder, clean in saved if inputs is None else ((inputs, (False, True)),):
        for f in glob.glob(f"{folder}/*.pkl"):
            if ("pythia-12b" in Path(f).name) in clean:
                d = pickle.load(open(f, "rb"))
                if d["rep"] == replacement:
                    raw[d["task"], d["model"].split("/")[-1]] = next(v for t, v in d["D"].items() if np.isclose(t, threshold))["X"]
    wanted = [n for n in dict.fromkeys(c for x in raw.values() for c in x) if not left_out(n, vertices)]
    out = {}
    for s in settings:
        x = raw[s["task"], s["model"]].loc[s["frame"].step]
        if not np.allclose(x["num_edges"], s["frame"].num_edges):
            raise ValueError(f"Graph metrics and scores do not match: {s['task']}, {s['model']}")
        x = pd.DataFrame({n: x[n].bfill().ffill().fillna(0.) if n in x else 0. for n in wanted}, index=x.index)
        out[s["task"], s["model"]] = x = size_free(x, s["frame"].num_nodes.iloc[0], chance.loc[s["task"], s["model"]].reindex(x.index).bfill().ffill(), vertices)
    return out, list(x)


def all_phases(results):
    """{(task, model): ([(first, end)], [whether the cut before each phase failed a robustness check])} with every firm or moving cut."""
    checked = pd.read_csv(Path(results) / "robustness/cuts.csv")
    weak, out = set(checked[~checked.solid][["task", "model", "at"]].itertuples(index=False, name=None)), {}
    for c in json.loads((Path(results) / "cuts.json").read_text()):
        key = c["task"], c["model"]
        out[key] = [tuple(p) for p in c["stretches"]], [False, *((*key, t["at"]) in weak for t in c["transitions"] if t["kind"] != "merged")]
    return out


def solid_phases(results, settings):
    """{(task, model): [(first, end)]} between the cuts that passed the robustness checks."""
    good = pd.read_csv(Path(results) / "robustness/cuts.csv")
    keep = set(good[good.solid][["task", "model", "at"]].itertuples(index=False, name=None))
    n = {(s["task"], s["model"]): len(s["frame"]) for s in settings}
    return {(c["task"], c["model"]): stretches([t for t in c["transitions"] if (c["task"], c["model"], t["at"]) in keep],
                                               n[c["task"], c["model"]]) for c in json.loads((Path(results) / "cuts.json").read_text())}


def overlap(before, after):
    """Columnwise, from -1 (later values always lower) to 1 (always higher)."""
    return np.sign(after[:, None] - before[None]).mean((0, 1))


def spread(values):
    t = np.arange(len(values)) - (len(values) - 1) / 2
    rest = values - values.mean(0)
    rest = rest - t[:, None] * (t @ rest) / (t @ t)
    return np.sqrt((rest ** 2).sum(0) / (len(values) - 2))


def own(first, end, last):
    """Checkpoints of one phase; a shared cut belongs to the later phase."""
    return slice(first, end + (end == last))


def distributions(values, phases):
    rows = []
    for i, (a, b) in enumerate(phases):
        x = values[own(a, b, len(values) - 1)]
        q = np.quantile(x, [.05, .25, .5, .75, .95], axis=0)
        rows.append(dict(phase=i + 1, first=a, end=b, checkpoints=len(x), q05=q[0], q25=q[1], median=q[2], q75=q[3], q95=q[4],
                         spread=spread(x) if len(x) >= SHORT_SPREAD else np.full(x.shape[1], np.nan)))
    return rows


def compare(values, before, after, unit):
    """Level change (in `unit`), overlap and log2 ratio of spreads between two phases, or None if one is too short."""
    x, y = (values[own(a, b, len(values) - 1)] for a, b in (before, after))
    if min(len(x), len(y)) < SHORT_LEVEL:
        return None
    ratio = np.full(x.shape[1], np.nan)
    if min(len(x), len(y)) >= SHORT_SPREAD:
        u, v = spread(x), spread(y)
        ok = (u > 1e-12) & (v > 1e-12)
        ratio[ok] = np.log2(v[ok] / u[ok])
    return dict(level=(np.median(y, 0) - np.median(x, 0)) / unit, overlap=overlap(x, y), spread=ratio)


def against_nearby(values, steps, before, after):
    """How the real change compares with the same windows moved 4 to 24 checkpoints earlier and later (0 to 1, .5 expected
    from drift alone), for level, overlap and spread; None if there is no room. Earlier and later places count equally, so a
    metric that merely changes more slowly as training goes on gives .5. Windows: up to SIDE checkpoints beside the cut."""
    last = len(values) - 1
    left, right = min(before[1] - before[0], SIDE), min(after[1] + (after[1] == last) - after[0], SIDE)
    gap, cut, even = after[0] - before[1], before[1], int(np.searchsorted(steps, EVEN))
    if min(left, right) < SHORT_LEVEL or cut - left < even:
        return None
    room = min(24, cut - left - even, len(values) - gap - right - cut)
    if room < 8:
        return None
    size = {}
    for c in [cut, *(cut + d * sign for d in range(4, room + 1) for sign in (-1, 1))]:
        x, y = values[c - left:c], values[c + gap:c + gap + right]
        size.setdefault("level", []).append(np.abs(np.median(y, 0) - np.median(x, 0)))
        size.setdefault("overlap", []).append(np.abs(overlap(x, y)))
        if min(left, right) >= SHORT_SPREAD:
            u, v = np.maximum(spread(x), 1e-9), np.maximum(spread(y), 1e-9)
            size.setdefault("spread", []).append(np.abs(np.log(v / u)))
    out = dict(spread=np.full(values.shape[1], np.nan))
    for k, v in size.items():
        v = np.array(v)
        out[k] = (v[1:] < v[0]).mean(0) + (v[1:] == v[0]).mean(0) / 2
    return out


def main_rise(score, phases):
    """Index of the phase in which the score gains most, or None if it gains nothing."""
    gains = [np.polyfit(np.arange(b - a + 1), score[a:b + 1], 1)[0] * (b - a) for a, b in phases]
    best = int(np.argmax(gains))
    return best if gains[best] > 0 else None


def aligned(score, phases):
    """{"across the main rise": (phase before, phase after), "after it, to the end": (phase after, last phase)}."""
    k, out = main_rise(score, phases), {}
    if k is not None and 0 < k < len(phases) - 1:
        out["across the main rise"] = (phases[k - 1], phases[k + 1])
    if k is not None and k + 2 < len(phases):
        out["after it, to the end"] = (phases[k + 1], phases[-1])
    return out


def groups(similarity, tasks, sizes, draws=2000, seed=0):
    """Mean of a settings x settings similarity over pairs with the same task, the same size, and neither; and permutation
    p-values that sharing the task, or the size, makes settings more alike."""
    corr, (i, j) = similarity, np.triu_indices(len(similarity), 1)
    task, size = np.unique(tasks, return_inverse=True)[1], np.unique(sizes, return_inverse=True)[1]
    value, rng = corr[i, j], np.random.default_rng(seed)
    same_task, same_size = task[i] == task[j], size[i] == size[j]
    neither = ~same_task & ~same_size
    out = dict(same_task=value[same_task].mean(), same_size=value[same_size].mean(), neither=value[neither].mean())
    for name, label, group in (("task", task, size), ("size", size, task)):
        real, null = value[label[i] == label[j]].mean(), []
        for _ in range(draws):  # shuffle the label within the other one
            new = label.copy()
            for g in np.unique(group):
                at = np.flatnonzero(group == g)
                new[at] = rng.permutation(new[at])
            null.append(value[new[i] == new[j]].mean())
        out[f"p_{name}"] = (1 + np.sum(np.array(null) >= real - 1e-12)) / (draws + 1)
    return out


QUANTILES = ["q05", "q25", "median", "q75", "q95"]
GROUPS = ["All metrics", "Topology", "Hub turnover", "Hub composition"]


KINDS = ["Start", "Fast rise", "Slow rise", "Plateau", "Fall"]
UNCLEAR = "Unclear start"
CHANGE = .25  # a start may change the fitted score by this share of its range; the largest is .18
FAST = .033  # share of the fitted score range gained per checkpoint: middle of the widest gap (.019 to .057) between all rising phases


def kinds(score, phases, fast=FAST, visible=VISIBLE):
    """What the score does in each phase. "Start" is the stretch before the fast rise (without one, the first phase) as long
    as the score has hardly changed yet; a first phase that is not has no separable beginning: "Unclear start"."""
    parts, line = describe(score, sorted({b for _, b in phases[:-1]} | {a for a, _ in phases[1:]}), visible=visible)
    size, out = max(np.ptp(line), 1e-12), []
    for a, b in phases:
        way = max(parts, key=lambda q: min(q["end"], b) - max(q["first"], a))["direction"]
        rate = (line[b] - line[a]) / (b - a) / size
        out.append({"flat": "Plateau", "falling": "Fall"}.get(way) or ("Fast rise" if rate > fast else "Slow rise"))
    before = out.index("Fast rise") if "Fast rise" in out else 1
    still = [i < before and (i == 0 and k == "Plateau" or np.ptp(line[:b + 1]) <= CHANGE * size) for i, ((_, b), k) in enumerate(zip(phases, out))]
    first = still.index(False) if False in still else len(still)
    return ["Start"] * first + out[first:] if first else [UNCLEAR, *out[1:]]


def dip(score, phases, labels, deep=.05):
    """The checkpoint of a brief drop just before the fast rise, or None: at least `deep` of the score range below the start,
    and no more than two checkpoints in its lower half. Too short to be a phase, so it is only marked."""
    if labels[:2] != ["Start", "Fast rise"]:
        return None
    score, first = np.asarray(score, float), phases[1][0]
    usual = float(np.median(score[:max(first - 2, 3)]))
    near = np.arange(max(first - 3, 1), min(first + 3, len(score)))
    at = int(near[score[near].argmin()])
    drop = usual - score[at]
    if drop < deep * np.ptp(score) or drop < 5 * np.median(np.abs(score[:max(first - 2, 3)] - usual)):
        return None
    return at if (score[near] < usual - drop / 2).sum() <= 2 else None


def pooled(values, phases, labels):
    """(kind, its checkpoints' values, its phases), once per kind (not for unclear starts)."""
    for kind in KINDS:
        at = [p for p, k in zip(phases, labels) if k == kind]
        if at:
            yield kind, np.concatenate([values[own(a, b, len(values) - 1)] for a, b in at]), at


LEVELS = (np.arange(200) + .5) / 200
GROUPS = ["All metrics", "Topology", "Hub turnover", "Hub composition"]
QUANTILES = ["q05", "q25", "median", "q75", "q95"]


def shape(values):
    """Inverse distribution function of every metric at 200 even levels."""
    return np.quantile(values, LEVELS, axis=0, method="inverted_cdf")


def wasserstein(one, other):
    """Distance per metric between two distributions given by `shape`: how far values must move to turn one into the other."""
    return np.abs(one - other).mean(0)


GAPS = ["same", "under 3x", "3 to 10x", "10 to 50x", "over 50x"]


def by_gap(distance, tasks, millions, draws=500, seed=0):
    """Mean distance between two settings by how many times larger one model is, for the same task and for different tasks, with
    95% intervals from resampling whole settings (every setting is in many pairs). Fewer than 3 pairs are left out."""
    i, j = np.triu_indices(len(distance), 1)
    size, tasks, value = np.log(np.asarray(millions, float)), np.asarray(tasks), distance[i, j]
    ratio = np.exp(np.abs(size[i] - size[j]))
    step = np.where(ratio < 1.01, 0, 1 + np.digitize(ratio, [3, 10, 50]))
    rng, n, out = np.random.default_rng(seed), len(distance), []
    times = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)])
    weight = times[:, i] * times[:, j]
    for same in (True, False):
        for g, name in enumerate(GAPS):
            at = np.flatnonzero((step == g) & ((tasks[i] == tasks[j]) == same))
            if len(at) < 3:
                continue
            total = weight[:, at].sum(1)
            means = (weight[:, at] @ value[at])[total > 0] / total[total > 0]
            low, high = np.quantile(means, [.025, .975])
            out.append(dict(same_task=same, gap=name, distance=value[at].mean(), low=low, high=high, pairs=len(at)))
    return out


def results(settings, artifacts, folder, phases_folder=None, replacement=data.REPLACEMENT, threshold=data.THRESHOLD, vertices="all", inputs=None):
    """Write graph_series, graph_phases, graph_changes, graph_distances, graph_gaps, graph_between, graph_map and graph_checkpoints (parquet) and graph_similarity.json, which the dashboard pages read."""
    folder = Path(folder)
    metrics, names = load(artifacts, settings, folder / CHANCE, replacement, threshold, vertices, inputs)
    found, series, rows, kept = all_phases(phases_folder or folder), [], [], []
    for s in settings:
        key = s["task"], s["model"]
        x, steps, (phases, weak) = metrics[key].to_numpy(float), s["frame"].step.to_numpy(), found[key]
        series.append(metrics[key].assign(step=steps, score=s["frame"].score.to_numpy(), task=key[0], model=key[1]).reset_index(drop=True))
        labels = kinds(s["frame"].score.to_numpy(), phases)
        for kind, v, at in pooled(x, phases, labels):
            kept.append(dict(kind=kind, task=key[0], model=key[1], checkpoints=len(v), shape=shape(v),
                             steps=", ".join(f"{steps[a]:,} to {steps[b]:,}" for a, b in at)))
    # one unit per metric: its standard deviation over all settings and kinds of phase, each counted equally
    unit = np.std([k["shape"] for k in kept], axis=(0, 1))
    unit = np.where(unit > 1e-12, unit, np.inf)
    for s in settings:
        key = s["task"], s["model"]
        x, steps, (phases, weak), before = metrics[key].to_numpy(float), s["frame"].step.to_numpy(), found[key], None
        labels = kinds(s["frame"].score.to_numpy(), phases)
        for r in distributions(x, phases):
            now = shape(x[own(r["first"], r["end"], len(x) - 1)])
            moved = np.full(len(names), np.nan) if before is None else wasserstein(before, now) / unit
            before = now
            rows.append(pd.DataFrame(dict(metric=names, moved=moved, **{k: r[k] for k in (*QUANTILES, "spread")})).assign(
                task=key[0], model=key[1], phase=r["phase"], first=r["first"], end=r["end"], first_step=int(steps[r["first"]]),
                end_step=int(steps[r["end"]]), checkpoints=r["checkpoints"], kind=labels[r["phase"] - 1], weak=weak[r["phase"] - 1]))
    inside = {g: np.array([(g == GROUPS[0] or block(n) == g) and np.isfinite(u) for n, u in zip(names, unit)]) for g in GROUPS}
    pairs, gaps, similar = [], [], {g: {} for g in GROUPS}
    millions = lambda m: float(m[7:-1]) * (1000 if m[-1] == "b" else 1)
    for kind in KINDS:
        k = [v for v in kept if v["kind"] == kind]
        apart = np.array([[wasserstein(a["shape"], b["shape"]) / unit for b in k] for a in k])
        for g in GROUPS:
            d = apart[:, :, inside[g]].mean(2)
            pairs += [dict(kind=kind, group=g, a=i, b=j, task_a=u["task"], model_a=u["model"], task_b=v["task"], model_b=v["model"],
                           steps_a=u["steps"], checkpoints_a=u["checkpoints"], distance=d[i, j]) for i, u in enumerate(k) for j, v in enumerate(k)]
            if len(k) > 5:
                gaps += [dict(kind=kind, group=g, **v) for v in by_gap(d, [v["task"] for v in k], [millions(v["model"]) for v in k])]
                similar[g][kind] = dict(settings=len(k), **{n: float(v if n.startswith("p_") else -v) for n, v in groups(
                    -d, [v["task"] for v in k], [v["model"] for v in k]).items()})
    for g in GROUPS:  # any two rows, of any kind: what "far apart" means
        some = np.random.default_rng(0).integers(len(kept), size=(4000, 2))
        similar[g]["any two"] = float(np.mean([(wasserstein(kept[a]["shape"], kept[b]["shape"]) / unit)[inside[g]].mean() for a, b in some if a != b]))
    from .between import checkpoints, tables
    from .changes import changes
    named = []
    for s in settings:
        key = s["task"], s["model"]
        for i, c in enumerate(changes(metrics[key].to_numpy(float), found[key][0])):
            named.append(pd.DataFrame(dict(metric=names, **c)).assign(task=key[0], model=key[1], phase=i + 2))  # phase: the later one
    pd.concat(named, ignore_index=True).to_parquet(folder / "graph_changes.parquet", index=False)
    keys = {(s["task"], s["model"]): s["frame"] for s in settings}
    between, places, similar["map"] = tables(*(every := ({k: metrics[k].to_numpy(float) for k in keys}, names, {k: found[k][0] for k in keys}, {
        k: kinds(f.score.to_numpy(), found[k][0]) for k, f in keys.items()}, {k: f.step.to_numpy() for k, f in keys.items()})), unit)
    single, similar["checkpoints"] = checkpoints(*every)
    single.to_parquet(folder / "graph_checkpoints.parquet", index=False)
    between.to_parquet(folder / "graph_between.parquet", index=False)
    places.to_parquet(folder / "graph_map.parquet", index=False)
    rows = pd.concat(rows, ignore_index=True)
    dips = []
    for s in settings:
        score, steps = s["frame"].score.to_numpy(), s["frame"].step.to_numpy()
        phases = found[s["task"], s["model"]][0]
        at = dip(score, phases, kinds(score, phases))
        if at is not None:
            dips.append(dict(task=s["task"], model=s["model"], step=int(steps[at]), score=float(score[at]), start=float(np.median(score[:9]))))
    pd.DataFrame(dips, columns=["task", "model", "step", "score", "start"]).to_csv(folder / "dips.csv", index=False)
    pd.concat(series).to_parquet(folder / "graph_series.parquet", index=False)
    rows.to_parquet(folder / "graph_phases.parquet", index=False)
    pd.DataFrame(gaps).to_parquet(folder / "graph_gaps.parquet", index=False)
    pd.DataFrame(pairs).to_parquet(folder / "graph_distances.parquet", index=False)
    (folder / "graph_similarity.json").write_text(json.dumps(similar, indent=1))
    return rows
