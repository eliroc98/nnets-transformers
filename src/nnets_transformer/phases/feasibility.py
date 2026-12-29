"""Step 1: the phases of every setting, how firmly each cut is supported, and how they depend on the method's choices."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .rule import fate, find_bends, phases, refits, stretches, support, transitions

VARIANTS = {"price 2": dict(price=2), "price 4": dict(price=4), "shortest 2": dict(shortest=2),
            "shortest 5": dict(shortest=5), "dips kept": dict(dips=True), "time in steps": {}, "to step 100000": {}}


def one(s):
    """(one row for the setting, one row per phase, the cuts with their refits)"""
    steps, score = s["frame"].step.to_numpy(), s["frame"].score.to_numpy()
    p, name = phases(steps, score), dict(task=s["task"], model=s["model"])
    again = refits(score)
    shares, text = support(p["bends"], again), lambda bends: " ".join(str(steps[b]) for b in bends)
    row = dict(name, checkpoints=len(steps), phases=len(p["parts"]), bends=text(p["bends"]),
               support=" ".join(f"{v:.2f}" for v in shares),
               **{k: p[k] for k in ("kind", "strong", "baseline", "threshold", "median_after", "rise")})
    row["start_step"] = None if p["start"] is None else int(steps[p["start"]])
    for variant, options in VARIANTS.items():
        y = score[steps <= 100000] if variant == "to step 100000" else score
        row[variant] = text(find_bends(y, time=steps if variant == "time in steps" else None, **options))
    rows = [dict(name, phase=i + 1, first_step=int(steps[q["first"]]), end_step=int(steps[q["end"]]),
                 checkpoints=q["checkpoints"], direction=q["direction"], gain=q["gain"], rate=q["rate"], noise=q["noise"],
                 support_of_start=None if i == 0 else shares[i - 1]) for i, q in enumerate(p["parts"])]
    cuts = dict(name, cuts=[dict(at=b, step=int(steps[b]), **f) for b, f in zip(p["bends"], fate(p["bends"], again))], refits=again,
                transitions=transitions(p["bends"], again), stretches=stretches(transitions(p["bends"], again), len(steps)))
    return row, rows, cuts


def tables(settings, workers=4):
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(one, settings))
    return pd.DataFrame([r for r, _, _ in out]), pd.DataFrame([q for _, rows, _ in out for q in rows]), [c for *_, c in out]
