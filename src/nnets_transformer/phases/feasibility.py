"""Step 1: how many checkpoints each performance phase has, under each way of reading a crossing."""
import pandas as pd

from .rule import CROSSINGS, MIN_CHECKPOINTS, phases, placements

LIMITS = ((.1, .9), (.05, .95))


def table(settings):
    rows = []
    for s in settings:
        steps, edges = s["frame"].step.to_numpy(), s["frame"].num_edges
        for low, high in LIMITS:
            for how in CROSSINGS:
                p = phases(steps, s["frame"].score, how, low, high)
                row = dict(task=s["task"], model=s["model"], low=low, high=high, crossing=how, checkpoints=len(steps),
                           **{k: p[k] for k in ("kind", "start", "end", "gain", "peak")})
                if p["lengths"]:
                    a, b = p["onset"], p["saturation"]
                    row.update(onset_step=int(steps[a]), saturation_step=int(steps[b]), before=a, during=b - a,
                               after=len(steps) - b, placements=placements(p["lengths"]),
                               live_before=float((edges[:a] > 0).mean()) if a else float("nan"),
                               three_phases=min(p["lengths"]) >= MIN_CHECKPOINTS,
                               before_after=min(a, len(steps) - b) >= MIN_CHECKPOINTS)
                rows.append(row)
    return pd.DataFrame(rows)
