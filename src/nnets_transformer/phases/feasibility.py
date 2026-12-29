"""Step 1: the phases of every setting, and how they depend on the choices in the rule."""
import pandas as pd

from .rule import ALPHA, FLAT, MIN_RISE, phases

VARIANTS = {"rule": {}, "no minimum rise": dict(min_rise=0.), "flat to 64": dict(flat=64), "flat to 128": dict(flat=128),
            "flat to 512": dict(flat=512), "level 0.05": dict(alpha=.05), "level 0.001": dict(alpha=.001)}


def table(settings):
    rows = []
    for s in settings:
        steps = s["frame"].step.to_numpy()
        for name, options in VARIANTS.items():
            p = phases(steps, s["frame"].score, **options)
            row = dict(task=s["task"], model=s["model"], variant=name, checkpoints=len(steps),
                       **{"flat_to": FLAT, "alpha": ALPHA, "min_rise": MIN_RISE},
                       **{k: p[k] for k in ("kind", "baseline", "threshold", "median_after", "rise", "strong")})
            row.update({"flat_to" if k == "flat" else k: v for k, v in options.items()})
            if p["start"] is not None:
                row.update(start_step=int(steps[p["start"]]), before=p["start"], after=len(steps) - p["start"])
            if p["lengths"]:
                row.update(settled_step=int(steps[p["settled"]]), rising=p["lengths"][1], settled=p["lengths"][2])
            rows.append(row)
    return pd.DataFrame(rows)
