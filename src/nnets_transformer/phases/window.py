"""Do the phases depend on how many of the last checkpoints measure the similarity of neighbouring checkpoints (rule.TAIL)?

The whole procedure (cuts, refits on random subsets, treatment of every cut, kinds of phase) is repeated with other numbers of
checkpoints and compared with the saved phases. A retained boundary is recovered when the new fit has a cut within NEAR checkpoints
of it or of its transition zone, as in the other robustness checks."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import rule
from .graph import kinds

NEAR = 3      # checkpoints between a boundary and the cut that recovers it
EARLY = 8000  # last step of an early boundary
WINDOWS = (40, 80)


@contextmanager
def last(checkpoints):
    """Measure the similarity of neighbouring checkpoints on this many of the last ones."""
    before, rule.TAIL = rule.TAIL, checkpoints
    try:
        yield
    finally:
        rule.TAIL = before


def retained(transitions):
    return [c for c in transitions if c["kind"] != "merged"]


def near(cut, places):
    return any(cut["first"] - NEAR <= k <= cut["end"] + NEAR for k in places)


def fit(job):
    """The cuts of one curve with one window; with `full`, also what becomes of every cut and the kinds of the phases."""
    window, score, full = job
    with last(window):
        factor, cuts = rule.inflation(rule.without_dips(score)), rule.find_bends(score)
        out = dict(r=(factor - 1) / (factor + 1), cuts=[int(b) for b in cuts])
        if full:
            out["transitions"] = rule.transitions(cuts, rule.refits(score))
            out["kinds"] = kinds(score, rule.stretches(out["transitions"], len(score)))
    return out


def compare(setting, saved, window, new):
    """(one row for the setting, one row per retained boundary of the saved phases)"""
    steps, score = setting["frame"].step.to_numpy(), setting["frame"].score.to_numpy(float)
    name = dict(task=setting["task"], model=setting["model"], window=window)
    old, kept = retained(saved["transitions"]), [c["at"] for c in retained(new["transitions"])]
    before = kinds(score, rule.stretches(saved["transitions"], len(score)))
    row = dict(name, r=new["r"], cuts=" ".join(str(steps[b]) for b in new["cuts"]), retained=" ".join(str(steps[b]) for b in kept),
               same_cuts=new["cuts"] == [c["at"] for c in saved["cuts"]], same_kinds=new["kinds"] == before,
               fast_rise="Fast rise" in new["kinds"], fast_rise_before="Fast rise" in before,
               new_boundaries=sum(not any(near(c, [b]) for c in old) for b in kept))
    return row, [dict(name, step=int(steps[c["at"]]), kind=c["kind"], early=bool(steps[c["at"]] <= EARLY),
                      recovered=near(c, new["cuts"]), recovered_and_retained=near(c, kept)) for c in old]


def results(settings, cuts, windows=WINDOWS, workers=6):
    """(settings table, boundaries table). Stops if the default window does not give the saved cuts, since the comparison
    would then mix two versions of the procedure."""
    saved = {(c["task"], c["model"]): c for c in cuts}
    keys, scores = [(s["task"], s["model"]) for s in settings], [s["frame"].score.to_numpy(float) for s in settings]
    if set(keys) != set(saved):
        raise ValueError("The saved phases are of other settings than the exports")
    with ProcessPoolExecutor(workers) as pool:
        base = pool.map(fit, [(rule.TAIL, y, False) for y in scores])
        jobs = [(s, k, w) for s, k in zip(settings, keys) for w in windows]
        found = pool.map(fit, [(w, s["frame"].score.to_numpy(float), True) for s, _, w in jobs])
        changed = [k for k, b in zip(keys, base) if b["cuts"] != [c["at"] for c in saved[k]["cuts"]]]
        if changed:
            pool.shutdown(cancel_futures=True)
            raise ValueError(f"The default window does not reproduce the saved cuts of {changed}")
        out = [compare(s, saved[k], w, new) for (s, k, w), new in zip(jobs, found)]
    return pd.DataFrame([r for r, _ in out]), pd.DataFrame([b for _, rows in out for b in rows])


def summary(settings, boundaries):
    lines = []
    for window, rows in settings.groupby("window"):
        b = boundaries[boundaries.window == window]
        groups = {"all": b, f"up to step {EARLY}": b[b.early], "later": b[~b.early], "firm": b[b.kind == "firm"], "zone": b[b.kind == "zone"]}
        lines += [f"last {window} checkpoints"]
        lines += [f"  {name}: {g.recovered.sum()} of {len(g)} recovered, {g.recovered_and_retained.sum()} also retained" for name, g in groups.items()]
        lines += [f"  retained boundaries without a match before: {rows.new_boundaries.sum()}",
                  f"  settings: {rows.same_cuts.sum()} of {len(rows)} with the same cuts, {rows.same_kinds.sum()} with the same kinds of phase",
                  f"  fast rise in {rows.fast_rise.sum()} settings, before in {rows.fast_rise_before.sum()}; "
                  f"{(rows.fast_rise == rows.fast_rise_before).sum()} of {len(rows)} settings agree"]
    return "\n".join(lines)
