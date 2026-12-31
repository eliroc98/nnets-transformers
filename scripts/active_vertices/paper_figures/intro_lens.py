"""Render Figure 1 from saved phase fits and influence networks.

With nnets-phases/src on PYTHONPATH, run this script with the export
directory and the phases-first results directory. The optional third
argument overrides the output PDF path.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from nnets_transformer.analysis.vertices import active, lowest_similarity, restrict
from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.phases.data import REPLACEMENT
from nnets_transformer.phases.hubs import members, site

TASK, MODEL = "greater_than", "pythia-1b"
STEPS = (0, 1000, 2000, 3000, 10000, 143000)
CHECKPOINT = dict(lw=.6, ls=(0, (3, 2.5)))  # line from a highlighted point to its training step
BOUNDARY = dict(lw=.7, ls="--")
INK, SOFT, EDGE, LENS = "#162940", "#495e74", "#d0d9e3", "#9aa7b5"
ACCENT = "#1a5b88"
KINDS = ("mlp.post", "attn.z", "attn.v", "attn.k", "attn.rot_k", "attn.q", "attn.rot_q")
# Later figures use blue, orange, green, amber and pink for the training phases, so components avoid them.
NAMES = ("MLP", "O", "V", "K", "K (rot)", "Q", "Q (rot)")
COLOR = dict(zip(KINDS, ("#8e1b3a", "#b93fc6", "#8a8f00", "#12a4b8", "#12a4b8", "#5638b0", "#5638b0")))
COLOR["embed"] = "#30343f"
FLOOR, B = .2, .43
SIZE = (7.2, 4.85)
PHASES = (("Early training", "#eef2f6"), ("Middle interval", "#fceadc"), ("Later training", "#e6f3ed"))
GRID_LEFT, GRID_WIDTH, GRID_GAP = .188, .1185, .0165
# Figure heights: each panel holds a graph above its grid, and the lens ends at the panel's top.
PANEL_BOTTOM, GRID_BOTTOM, GRID_HEIGHT, GRAPH_BOTTOM, GRAPH_HEIGHT, PANEL_TOP = .0142, .0198, .4754, .5115, .0809, .6099


def grid_left(column):
    return GRID_LEFT + column * (GRID_WIDTH + GRID_GAP)


def tint(color, value):
    return tuple(1 - (FLOOR + (1 - FLOOR) * value) * (1 - np.array(to_rgb(color))))


def stripes(a, x, y, color, z=2, half=False):
    """Diagonal stripes in a square, or in its lower right half; exact polygons, so that they print the same everywhere."""
    n = 3
    for k in range(-n, n):
        lo, hi = (k + .25) / n, (k + .75) / n  # band lo <= u - v <= hi of the unit square, u right and v up
        if half and hi <= 0:
            continue
        lo = max(lo, 0) if half else lo
        p = [(max(lo, 0), max(-lo, 0)), (max(hi, 0), max(-hi, 0))] + ([(0, 0)] if lo < 0 < hi else [])
        q = [(min(1, 1 + hi), min(1, 1 - hi)), (min(1, 1 + lo), min(1, 1 - lo))] + ([(1, 1)] if lo < 0 < hi else [])
        pts = np.array(p + q); c = pts.mean(0); pts = pts[np.argsort(np.arctan2(*(pts - c).T[::-1]))]
        a.add_patch(Polygon(np.c_[x - B + 2 * B * pts[:, 0], y + a.up * (-B + 2 * B * pts[:, 1])], fc=color, lw=0, zorder=z))


def square(a, x, y, color, s=None, r=None):
    """s, r: strength as a sending and as a receiving hub, None if it is not one."""
    a.add_patch(Rectangle((x - B, y - B), 2 * B, 2 * B, fc="white" if s is None else tint(color, s), lw=0, zorder=1))
    if r is not None:
        if s is not None:
            a.add_patch(Polygon([(x - B, y - a.up * B), (x + B, y - a.up * B), (x + B, y + a.up * B)], fc="white", lw=0, zorder=1.5))
        stripes(a, x, y, tint(color, r), half=s is not None)
    a.add_patch(Rectangle((x - B, y - B), 2 * B, 2 * B, fc="none", ec=EDGE if s is None and r is None else tint(color, max(s or 0, r or 0)), lw=.45, zorder=3))


def time_axis(steps):
    anchors = (0, 8, 128, 1000, 4000, 10000, 30000, 143000)
    return np.interp(np.log1p(steps), np.log1p(anchors), (0, .75, 1.5, 2.25, 3.75, 5, 6, 7))


def load_networks(exports):
    repository = Repository([str(exports)])
    (export, trajectory), = (
        setting
        for row, _, setting in rq._each_setting(repository, REPLACEMENT, lambda e, t: (e, t))
        if (row.task, row.model.split("/")[-1]) == (TASK, MODEL)
    )
    components = repository.select(export, "components", trajectory,
                                   ["step", "component", "metric", "value", "threshold"], threshold=.50)
    components = restrict(components, active(components, lowest_similarity(repository.select(
        export, "edges", trajectory, ["step", "source", "target", "similarity"]))))
    steps = sorted(components.step.unique())
    names = sorted(components.component.unique(), key=site)
    hub = {}
    for role, metric in (("Sending", "out_strength"), ("Receiving", "in_strength")):
        selected, columns = members(components[components.metric == metric], steps, positive=True)
        hub[role] = pd.DataFrame(selected, columns=columns)[names].to_numpy(bool)
    edges = repository.select(export, "edges", trajectory,
                              ["step", "source", "target", "strength"], threshold=.50)
    edges = edges[edges.step.isin(steps)]
    index = {name: i for i, name in enumerate(names)}
    weights = np.zeros((len(steps), len(names), len(names)))
    weights[np.searchsorted(steps, edges.step), edges.source.map(index),
            edges.target.map(index)] = edges.strength
    return dict(names=names, steps=steps, W=weights, hub=hub)


def draw_curve(fig, score, fit):
    ax = fig.add_axes([.207, .647, .763, .2787])
    steps = score.step.to_numpy()
    firm = [steps[t["at"]] for t in fit["transitions"] if t["kind"] == "firm"]
    assert firm == [1000, 4000]
    for (lo, hi), (_, color) in zip(zip([steps[0], *firm], [*firm, steps[-1]]), PHASES, strict=True):
        ax.axvspan(time_axis(lo), time_axis(hi), fc=color, lw=0)
    for t in fit["transitions"]:
        if t["kind"] == "firm":
            ax.axvline(time_axis(steps[t["at"]]), color=SOFT, **BOUNDARY)
    ax.plot(time_axis(steps), score.score, color=INK, lw=1.2)
    for step in STEPS:
        value = score.loc[score.step == step, "score"].item()
        ax.plot([time_axis(step)] * 2, [value, 1.17], color=LENS, zorder=1.3, **CHECKPOINT)
        ax.scatter(time_axis(step), value,
                   s=16, color=INK, edgecolors="white", linewidths=.45, zorder=5)
    ticks = (0, 8, 128, 1000, 2000, 3000, 4000, 10000, 30000, 143000)
    ax.set_xticks(time_axis(ticks), [f"{tick // 1000}k" if tick >= 1000 else str(tick) for tick in ticks])
    ax.set_yticks([.5, .75, 1])
    ax.set(xlim=(-.05, 7.05), ylim=(.42, 1.17), ylabel="P(correct)")
    ax.xaxis.tick_top()
    ax.tick_params(length=2, labelsize=6.7, colors=SOFT, pad=2)
    for tick, label in zip(ticks, ax.get_xticklabels(), strict=True):
        label.set(color=INK if tick in STEPS else LENS, weight="bold" if tick in STEPS else "normal")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(EDGE)
    ax.annotate("Training step", (0, 1), xycoords=("data", "axes fraction"), xytext=(-7, 4), textcoords="offset points",
                ha="right", va="bottom", color=SOFT, size=6.7, annotation_clip=False)
    return ax


# Illustrative graphs. Per step: vertices (type, x, y) in a unit square, edges.
GRAPHS = {
    0: (dict(e=("embed", 0, .5), q=("attn.q", .5, 1), k=("attn.k", .5, .5), v=("attn.v", .5, 0),
                         rq=("attn.rot_q", 1, 1), rk=("attn.rot_k", 1, .5)),
        "e-q e-k e-v q-rq k-rk"),
    1000: (dict(e=("embed", 0, .45), m=("mlp.post", .45, 0), k=("attn.k", .45, .9), rk=("attn.rot_k", 1, .9),
                             n=("mlp.post", 1, .3)),
           "e-m e-k e-n k-rk m-n"),
    2000: (dict(e=("embed", 0, .5), v=("attn.v", .4, 1), m=("mlp.post", .4, 0), z=("attn.z", 1, 1),
                             n=("mlp.post", 1, 0)),
           "e-v e-m v-z m-n m-z e-n"),
    3000: (dict(e=("embed", 0, 0), m=("mlp.post", .3, .8), v=("attn.v", .62, 0), n=("mlp.post", 1, .85),
                             z=("attn.z", 1, .1)),
           "e-m e-v m-v m-n v-z v-n"),
    10000: (dict(e=("embed", 0, .5), m=("mlp.post", .28, 0), v=("attn.v", .28, 1), z=("attn.z", .64, 1),
                              q=("attn.q", .64, .5), n=("mlp.post", 1, 0), y=("attn.z", 1, .8)),
            "e-m e-v e-q v-z m-z m-q m-n z-n q-y z-y"),
    143000: (dict(e=("embed", 0, .5), m=("mlp.post", .25, 0), v=("attn.v", .25, 1), z=("attn.z", .5, .72),
                               k=("attn.k", .5, .3), rk=("attn.rot_k", .74, .3), w=("attn.v", .74, 1), n=("mlp.post", .74, -.08),
                               y=("attn.z", 1, .72), o=("mlp.post", 1, .1)),
             "e-m e-v e-k e-z v-z m-z m-k m-n k-rk z-w z-n w-y rk-y rk-o n-o n-y z-y"),
}


def draw_lenses(fig, ax, score):
    """Open every highlighted point of the curve onto its panel, with the graph at the top of the panel."""
    for column, step in enumerate(STEPS):
        left, right = grid_left(column) - .005, grid_left(column) + GRID_WIDTH + .005
        point = fig.transFigure.inverted().transform(
            ax.transData.transform((time_axis(step), score.loc[score.step == step, "score"].item())))
        cone = [(left, PANEL_TOP), point, (right, PANEL_TOP)]
        style = dict(transform=fig.transFigure, clip_on=False)
        ax.add_patch(Polygon(cone, fc="#dfe5ec", alpha=.5, lw=0, zorder=1.4, **style))
        ax.add_patch(Polygon(cone, closed=False, fill=False, ec=LENS, lw=.7, zorder=1.5, **style))
        fig.add_artist(Rectangle((left, PANEL_BOTTOM), right - left, PANEL_TOP - PANEL_BOTTOM,
                                 transform=fig.transFigure, fill=False, ec=LENS, lw=.7))
        draw_graph(fig.add_axes([grid_left(column) + .012, GRAPH_BOTTOM, GRID_WIDTH - .024, GRAPH_HEIGHT]), *GRAPHS[step])


def draw_graph(ax, nodes, edges):
    ax.set(xlim=(-.05, 1.05), ylim=(-.1, 1.1))
    ax.axis("off")
    for edge in edges.split():
        source, target = (nodes[name][1:] for name in edge.split("-"))
        ax.annotate("", xy=target, xytext=source,
                    arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=.6, shrinkA=2.5, shrinkB=2.5, mutation_scale=5))
    for kind, x, y in nodes.values():
        ax.scatter(x, y, s=19, color=COLOR[kind], edgecolor="white", linewidth=.45, zorder=3, clip_on=False)


def draw_grids(fig, network, sites, indices):
    sent, received = network["W"].sum(2), network["W"].sum(1)
    sent, received = sent / sent[indices].max(), received / received[indices].max()
    total_layers = max(layer for layer, _ in sites) + 1
    width = GRID_WIDTH
    bottom, height = GRID_BOTTOM, GRID_HEIGHT
    for column, (step, t) in enumerate(zip(STEPS, indices, strict=True)):
        x0 = grid_left(column)
        ax = fig.add_axes([x0, bottom, width, height])
        ax.up = -1
        ax.set(xlim=(-.5, 6.5), ylim=(total_layers - .5, -1.5))
        ax.axis("off")
        for i, (layer, kind) in enumerate(sites):
            x = KINDS.index(kind) if layer >= 0 else 0
            s = sent[t, i] if network["hub"]["Sending"][t, i] else None
            r = received[t, i] if network["hub"]["Receiving"][t, i] else None
            square(ax, x, layer, COLOR[kind], s, r)
        for i, name in enumerate(NAMES):
            ax.text(i, total_layers - .05, name, rotation=90, ha="center", va="top", size=5.6, color=INK, clip_on=False)
        ax.text(.65, -1, "Embedding", ha="left", va="center", size=6.5, color=SOFT)
        if column == 0:
            for layer in (0, 5, 10, 15):
                ax.text(-.95, layer, str(layer), ha="right", va="center", size=6.5, color=SOFT, clip_on=False)
            ax.text(-2.1, (total_layers - 1) / 2, "Layer", rotation=90, ha="center", va="center",
                    size=7, color=SOFT, clip_on=False)


def draw_side(fig):
    """Left margin: the title of each step with its legend underneath. Positions are in rows of .128 inches."""
    row, size, gray = .128, 5.6, "#414c5b"
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, SIZE[0] / row), ylim=(0, SIZE[1] / row))
    ax.axis("off")
    ax.up = 1
    mark, text, name = 1.02, 2.0, 1.68  # x of symbols, titles and legend labels

    def title(y, number, words):
        ax.text(mark, y, str(number), color="white", ha="center", va="center", size=6.5, weight="bold",
                bbox=dict(boxstyle="circle,pad=.25", fc=ACCENT, ec="none"))
        for i, line in enumerate(words):
            ax.text(text, y - .95 * i, line, size=7, weight="bold", color=INK, va="center")
        return y - .95 * len(words) - .35

    y = title(34.3, 1, ("Identify training", "phases"))
    for label, color in PHASES:
        ax.add_patch(Rectangle((mark - B, y - B), 2 * B, 2 * B, fc=color, ec=LENS, lw=.45))
        ax.text(name, y, label, va="center", size=size, color=INK)
        y -= 1.1
    for label, color, style in (("Firm boundary", SOFT, BOUNDARY), ("Checkpoint", LENS, CHECKPOINT)):
        ax.plot([mark - B, mark + B], [y, y], color=color, **style)
        ax.text(name, y, label, va="center", size=size, color=INK)
        y -= 1.1

    y = title(22.5, 2, ("Build influence", "graphs"))
    for i, (kind, label) in enumerate((("embed", "Emb"), ("attn.q", "Q (rot)"), ("attn.v", "V"),
                                       ("mlp.post", "MLP"), ("attn.k", "K (rot)"), ("attn.z", "O"))):
        x, line = (0, 2.6, 5.85)[i % 3], y - 1.05 * (i // 3)
        ax.scatter(mark + x, line, s=19, color=COLOR[kind], lw=0)
        ax.text(name + x, line, label, va="center", size=size, color=INK)

    # The first line is level with layer 0 of the grids.
    layer0 = (GRID_BOTTOM + GRID_HEIGHT * 15.5 / 17) * SIZE[1] / row
    y = title(layer0, 3, ("Compare graph", "measures"))
    for label, values in (("Sending hub", {"s": 1}), ("Receiving hub", {"r": 1}), ("Both", {"s": 1, "r": 1}), ("Neither", {})):
        square(ax, mark, y, gray, **values)
        ax.text(name, y, label, va="center", size=size, color=INK)
        y -= 1.08
    y -= .15
    for i, value in enumerate(np.linspace(0, 1, 7)):
        square(ax, mark + i, y, gray, s=value)
    ax.text(mark - B, y - .95, "Weaker", va="center", size=size, color=INK)
    ax.text(mark + 6 + B, y - .95, "Stronger", ha="right", va="center", size=size, color=INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "images/intro_lens.pdf")
    args = parser.parse_args()
    network = load_networks(args.exports)
    sites = list(map(site, network["names"]))
    indices = [network["steps"].index(step) for step in STEPS]
    score = pd.read_parquet(args.results / "configurations/global-mean_0.50/graph_series.parquet",
                            columns=["task", "model", "step", "score"],
                            filters=[("task", "==", TASK), ("model", "==", MODEL)]).sort_values("step")
    assert score.step.tolist() == network["steps"]
    fit, = (r for r in json.loads((args.results / "cuts.json").read_text())
            if (r["task"], r["model"]) == (TASK, MODEL))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.labelsize": 7.5})
    fig = plt.figure(figsize=SIZE)
    curve = draw_curve(fig, score, fit)
    draw_lenses(fig, curve, score)
    draw_grids(fig, network, sites, indices)
    draw_side(fig)
    fig.savefig(args.output, bbox_inches=Bbox([[0, -.27], [SIZE[0], SIZE[1] - .12]]))  # room for the column names; no empty strip above the axis


if __name__ == "__main__":
    main()
