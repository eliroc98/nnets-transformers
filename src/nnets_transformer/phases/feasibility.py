"""Step 1: the phases of every setting, and how they depend on the choices in the rule."""
import pandas as pd

from .rule import phases

VARIANTS = {"rule": {}, "flat to 64": dict(flat=64), "flat to 512": dict(flat=512), "start window 10": dict(window=10),
            "start window 20": dict(window=20), "start level 0.05": dict(alpha=.05), "start level 0.001": dict(alpha=.001),
            "end windows 20, 40": dict(windows=(20, 40)), "end windows 10, 20": dict(windows=(10, 20)),
            "end level 0.01": dict(stable_alpha=.01)}


def table(settings):
    rows = []
    for s in settings:
        steps = s["frame"].step.to_numpy()
        for name, options in VARIANTS.items():
            p = phases(steps, s["frame"].score, **options)
            row = dict(task=s["task"], model=s["model"], variant=name, checkpoints=len(steps),
                       **{k: p[k] for k in ("kind", "baseline", "threshold", "median_after", "rise", "strong")})
            if p["start"] is not None:
                row.update(start_step=int(steps[p["start"]]), before=p["start"], after=len(steps) - p["start"])
            if p["lengths"]:
                row.update(stable_step=int(steps[p["stable"]]), rising=p["lengths"][1], stable=p["lengths"][2])
            rows.append(row)
    return pd.DataFrame(rows)
