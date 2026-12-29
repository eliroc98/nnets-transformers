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
from scipy.stats import rankdata

from . import data
from .rule import describe, stretches

CENTRALITIES = ["betweenness", "closeness_in", "closeness_out", "in_strength", "out_strength", "pagerank"]
LEFT_OUT = {"density", "admissible_density", "betweenness (median)", "pagerank (mean)"}  # duplicates; never vary
SHORT_LEVEL, SHORT_SPREAD, SIDE, EVEN = 5, 10, 20, 1000


def block(name):
    return "Hub turnover" if "churn" in name else "Hub composition" if "comp" in name else "Topology"


def load(artifacts, settings):
    """({(task, model): metrics by checkpoint}, metric names). A component type that is never a hub counts as 0."""
    raw = {}
    for folder, clean in (("phases-20261228", False), ("pythia-12b-clean-20261229", True)):
        for f in glob.glob(f"{artifacts}/{folder}/inputs/*.pkl"):
            if ("pythia-12b" in Path(f).name) == clean:
                d = pickle.load(open(f, "rb"))
                if d["rep"] == data.REPLACEMENT:
                    raw[d["task"], d["model"].split("/")[-1]] = d["D"][data.THRESHOLD]["X"]
    names = [n for n in dict.fromkeys(c for x in raw.values() for c in x) if n not in LEFT_OUT]
    out = {}
    for s in settings:
        x = raw[s["task"], s["model"]].loc[s["frame"].step]
        if not np.allclose(x["num_edges"], s["frame"].num_edges):
            raise ValueError(f"Graph metrics and scores do not match: {s['task']}, {s['model']}")
        out[s["task"], s["model"]] = pd.DataFrame({n: x[n].bfill().ffill().fillna(0.) if n in x else 0. for n in names}, index=x.index)
    return out, names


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


def alike(profiles, tasks, sizes, draws=2000, seed=0):
    """Mean rank correlation between the metric profiles (settings x metrics) of two settings: same task, same size,
    neither; and permutation p-values that sharing the task, or the size, makes profiles more alike."""
    ranks = np.apply_along_axis(rankdata, 1, profiles)
    corr, (i, j) = np.corrcoef(ranks), np.triu_indices(len(ranks), 1)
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


def kinds(score, phases, fast=FAST):
    """What the score does in each phase. "Start" is the stretch before the fast rise (without one, the first phase) as long
    as the score has hardly changed yet; a first phase that is not has no separable beginning: "Unclear start"."""
    parts, line = describe(score, sorted({b for _, b in phases[:-1]} | {a for a, _ in phases[1:]}))
    size, out = max(np.ptp(line), 1e-12), []
    for a, b in phases:
        way = max(parts, key=lambda q: min(q["end"], b) - max(q["first"], a))["direction"]
        rate = (line[b] - line[a]) / (b - a) / size
        out.append({"flat": "Plateau", "falling": "Fall"}.get(way) or ("Fast rise" if rate > fast else "Slow rise"))
    before = out.index("Fast rise") if "Fast rise" in out else 1
    still = [i < before and (i == 0 and k == "Plateau" or np.ptp(line[:b + 1]) <= CHANGE * size) for i, ((_, b), k) in enumerate(zip(phases, out))]
    first = still.index(False) if False in still else len(still)
    return ["Start"] * first + out[first:] if first else [UNCLEAR, *out[1:]]


def pooled(values, phases, labels):
    """One row per kind (not for unclear starts): quantiles over all checkpoints of the phases of that kind."""
    for kind in KINDS:
        at = [p for p, k in zip(phases, labels) if k == kind]
        if at:
            x = np.concatenate([values[own(a, b, len(values) - 1)] for a, b in at])
            yield kind, len(x), np.quantile(x, [.05, .25, .5, .75, .95], axis=0)


def profiles(table, group="All metrics"):
    """{kind of phase: settings x (metric, quantile)}. Every column is centred and scaled over all rows, so 0 is an average phase and two distributions do not look alike merely because low quantiles are below high ones."""
    d = table if group == "All metrics" else table[table.metric.map(block) == group]
    wide = d.pivot(index=["kind", "task", "model"], columns="metric", values=QUANTILES)
    sd = wide.std(ddof=0)
    wide = ((wide - wide.mean()) / sd).loc[:, sd > 1e-12]
    return {k: wide.xs(k, level="kind") for k in KINDS if k in wide.index.get_level_values("kind")}


def correlation(profile):
    """Rank correlation between the settings (rows) of one phase."""
    return np.corrcoef(np.apply_along_axis(rankdata, 1, np.asarray(profile)))


def results(settings, artifacts, folder):
    """Write graph_series, graph_phases and graph_kinds (parquet) and graph_similarity.json, which the dashboard pages read."""
    metrics, names = load(artifacts, settings)
    found, series, rows, kinded, folder = all_phases(folder), [], [], [], Path(folder)
    for s in settings:
        key = s["task"], s["model"]
        x, steps = metrics[key].to_numpy(float), s["frame"].step.to_numpy()
        series.append(metrics[key].assign(step=steps, score=s["frame"].score.to_numpy(), task=key[0], model=key[1]).reset_index(drop=True))
        phases, weak = found[key]
        labels = kinds(s["frame"].score.to_numpy(), phases)
        for r in distributions(x, phases):
            rows.append(pd.DataFrame(dict(metric=names, **{k: r[k] for k in (*QUANTILES, "spread")})).assign(
                task=key[0], model=key[1], phase=r["phase"], first=r["first"], end=r["end"], first_step=int(steps[r["first"]]),
                end_step=int(steps[r["end"]]), checkpoints=r["checkpoints"], kind=labels[r["phase"] - 1], weak=weak[r["phase"] - 1]))
        for kind, n, q in pooled(x, phases, labels):
            when = ", ".join(f"{steps[a]:,} to {steps[b]:,}" for (a, b), k in zip(phases, labels) if k == kind)
            kinded.append(pd.DataFrame(dict(metric=names, **dict(zip(QUANTILES, q)))).assign(task=key[0], model=key[1], kind=kind, checkpoints=n, steps=when))
    kinded = pd.concat(kinded, ignore_index=True)
    rows, similar = pd.concat(rows, ignore_index=True), {}
    for group in GROUPS:
        for kind, v in profiles(kinded, group).items():
            if len(v) > 5:
                similar.setdefault(group, {})[kind] = dict(settings=len(v), **{k: float(x) for k, x in alike(
                    v.to_numpy(), v.index.get_level_values("task"), v.index.get_level_values("model")).items()})
    pd.concat(series).to_parquet(folder / "graph_series.parquet", index=False)
    rows.to_parquet(folder / "graph_phases.parquet", index=False)
    kinded.to_parquet(folder / "graph_kinds.parquet", index=False)
    (folder / "graph_similarity.json").write_text(json.dumps(similar, indent=1))
    return rows
