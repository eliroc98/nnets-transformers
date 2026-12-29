"""Page: how alike are graphs within one kind of phase and across kinds. Reads graph_between, graph_checkpoints, graph_series and graph_similarity."""
from functools import lru_cache
from itertools import combinations
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from .networks import place, stamp
from .between import TRANSITION, principal
from .changes import FORM, named
from .graph import GROUPS, KINDS, block
from .graph_page import label
from .lead import KEYS, curves, dots, halves, progress

INK, SOFT, GREY = "#14110f", "#5c5f6b", "#c3c6d0"
MARKED = [0, 512, 1000, 3000, 10000, 143000]  # steps named on the average path
APART = [[0, "#f6f7fa"], [.3, "#d8d0f0"], [.65, "#8f78cf"], [1, "#3f2391"]]  # purple: different
USUAL = 10  # times that one kind directly follows another to be a usual step; the counts fall from 14 to 7
SHOW = dict(apart="The 15 that separate the phases most", alike="The 15 that stay most alike", moving="The 15 that stay most alike without being flat", all="All metrics")
TURN = [[0, "#1f5fa8"], [.25, "#86b0dc"], [.5, "#f6f7fa"], [.75, "#efb27a"], [1, "#c4600c"]]  # blue: down, orange: up
KIND_OF_CHANGE = dict(level="Level: the metric is higher or lower", spread="Fluctuation: it jumps around more or less", drift="Drift: it starts to rise or fall steadily")
COMMON = .25  # share of the cases of a usual step that must show a change for its metric to be listed
TOGETHER = dict(none="No aggregation: one size, one task", sizes="All sizes together, one task", tasks="All tasks together, one size", both="All sizes and tasks together")
MISSING = "No results yet. Run the graph command first."


def box(figure, i, j, share, **place):
    look = dict(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor="#eceef3", showline=True, linecolor="#dfe1e8", mirror=True, title_standoff=6)
    figure.update_xaxes(title=f"component {i} ({share[i - 1]:.0%})", **look, **place)
    figure.update_yaxes(title=f"component {j} ({share[j - 1]:.0%})", **look, **place)


def window(i, count):
    """Neighbouring checkpoints averaged into point i of the path of a single setting: up to 2 on both sides."""
    w = min(i, count - 1 - i, 2)
    return slice(i - w, i + w + 1)


def majority(points, steps, alone):
    """[(kind most checkpoints behind each path point are in, their share)]; a tie goes to the point's own kind, or the earlier one."""
    order = [*KINDS, TRANSITION]
    count = pd.crosstab(points.step, points.kind).reindex(index=steps, columns=order, fill_value=0).to_numpy(float)
    if alone:
        count = np.array([count[window(i, len(count))].sum(0) + count[i] / 10 for i in range(len(count))])
    top = count.argmax(1)
    return [(order[k], float(c[k] / c.sum())) for k, c in zip(top, count)]


def single_maps(points, share, colors, tasks, font):
    """Every checkpoint, on every pair of the first four components, and the path through training: the average of the settings
    shown, or for a single setting the mean over 5 neighbouring checkpoints."""
    alone = len(points[["task", "model"]].drop_duplicates()) == 1
    figure = make_subplots(2, 3, horizontal_spacing=.05, vertical_spacing=.1)
    points = points.sample(frac=1, random_state=0)  # so that no setting is always on top
    settings = points.groupby("step").size()
    path = points.groupby("step")[[f"c{i}" for i in range(1, 5)]].mean().loc[settings[settings == settings.max()].index]  # steps that every setting has
    if alone:
        path = pd.DataFrame({c: [path[c].iloc[window(i, len(path))].mean() for i in range(len(path))] for c in path}, index=path.index)
    marked = [v for v in MARKED if v in path.index]
    most = majority(points, list(path.index), alone)
    kind_at = np.array([k for k, _ in most])
    at_step = dict(zip(path.index, most))
    name = lambda v: f"{v // 1000}k" if v >= 1000 else str(v)
    for n, (i, j) in enumerate(combinations(range(1, 5), 2)):
        place, x, y = dict(row=n // 3 + 1, col=n % 3 + 1), f"c{i}", f"c{j}"
        for kind in [TRANSITION, *reversed(KINDS)]:
            d = points[points.kind == kind]
            figure.add_scattergl(x=d[x].round(2), y=d[y].round(2), name=kind, legendgroup=kind, showlegend=n == 0, legendrank=[*KINDS, TRANSITION].index(kind), mode="markers", opacity=.75 if alone else .5,
                                 marker=dict(size=9 if alone else 5 if kind in ("Start", "Fast rise") else 4, color=colors.get(kind, GREY)),
                                 text=[f"{tasks.get(t, t)}, {m}, step {v:,}" for t, m, v in zip(d.task, d.model, d.step)], hovertemplate="%{text}<extra>" + kind + "</extra>", **place)
        # the dots are drawn by WebGL, which covers ordinary traces, so the path is made of shapes, which stay on top
        trace = lambda some: "M" + "L".join(f"{u:.4f},{v:.4f}" for u, v in path[[x, y]].to_numpy()[some])
        look = dict(type="path", layer="above", legendgroup="path", **place)
        figure.add_shape(path=trace(slice(None)), line=dict(color=INK, width=6), name="path (smoothed)" if alone else "average path", showlegend=n == 0, legendrank=9, **look)
        starts = [v for v in range(len(path)) if v == 0 or kind_at[v] != kind_at[v - 1]]
        for a, b in zip(starts, [*starts[1:], len(path) - 1]):  # each stretch up to the next point has the colour of its first point
            if b > a:
                figure.add_shape(path=trace(slice(a, b + 1)), line=dict(color=colors.get(kind_at[a], GREY), width=3.5), **look)
        for v in marked:
            figure.add_shape(type="circle", layer="above", legendgroup="path", xsizemode="pixel", ysizemode="pixel", xanchor=path.loc[v, x], yanchor=path.loc[v, y], x0=-6, x1=6, y0=-6, y1=6,
                             fillcolor=colors.get(at_step[v][0], GREY), line=dict(color=INK, width=2), **place)
        figure.add_scatter(x=path[x], y=path[y], mode="markers", marker=dict(size=10, color="rgba(0,0,0,0)"), showlegend=False,  # invisible, for the hover text
                           text=[f"path at step {v:,}<br>{k}: {part:.0%} of the checkpoints behind it" for v, (k, part) in at_step.items()], hovertemplate="%{text}<extra></extra>", **place)
        for v in marked:
            figure.add_annotation(x=path.loc[v, x], y=path.loc[v, y], text=f"<b>{name(v)}</b>", showarrow=False, yshift=13, font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,.75)", borderpad=1, **place)
        box(figure, i, j, share, **place)
    figure.update_layout(height=860, font=font, plot_bgcolor="white", margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", itemsizing="constant"))
    return figure


def grids(table, random, font):
    """Two rows of kinds x kinds grids, one column per metric group. Difference: distance / `random`, the mean distance between two
    phases picked at random from all settings; so 0 is identical and 1 is as different as chance."""
    figure = make_subplots(2, len(GROUPS), horizontal_spacing=.025, vertical_spacing=.12, shared_yaxes=True, shared_xaxes=True, column_titles=[f"<b>{g}</b>" for g in GROUPS])
    for c, g in enumerate(GROUPS, 1):
        d = table[table.group == g].set_index(["a", "b"])
        part = {k: d[k].unstack().loc[KINDS, KINDS].to_numpy(float) for k in ("distance", "extra", "low", "high", "swapped", "pairs")}
        lost = {k: part[k] / random[g] for k in ("extra", "low", "high", "swapped")}
        apart, same = part["distance"] / random[g], np.eye(len(KINDS), dtype=bool)
        say = lambda v: "–" if np.isnan(v) else f"{v:.2f}".replace("-0.00", "0.00")
        words = [[f"{y} and {x}<br>difference {say(apart[i, j])}<br>Wasserstein distance {say(part['distance'][i, j])}<br>{part['pairs'][i, j]:.0f} pairs"
                  + ("" if i == j else f"<br>extra difference between phases {say(lost['extra'][i, j])}" + ("" if np.isnan(lost["low"][i, j]) else f" ({say(lost['low'][i, j])} to {say(lost['high'][i, j])})")
                     + f"<br>extra difference with another task's phases {say(lost['swapped'][i, j])}") for j, x in enumerate(KINDS)] for i, y in enumerate(KINDS)]
        for row, z in ((1, apart), (2, np.where(same, np.nan, lost["extra"]))):
            figure.add_heatmap(z=z, x=KINDS, y=KINDS, zmin=0, zmax=1.5, colorscale=APART, showscale=False, xgap=2, ygap=2, text=words, hoverongaps=False,
                               hovertemplate="%{text}<extra></extra>", row=row, col=c)
            for i, j in zip(*np.nonzero(np.isfinite(z))):
                figure.add_annotation(x=KINDS[j], y=KINDS[i], text=say(z[i, j]), showarrow=False, row=row, col=c, font=dict(size=13, color="white" if z[i, j] > .9 else INK))
        for i in range(len(KINDS)):
            if np.isfinite(apart[i, i]):
                figure.add_shape(type="rect", x0=i - .48, x1=i + .48, y0=i - .48, y1=i + .48, line=dict(color=INK, width=2), row=1, col=c)
    figure.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    figure.update_xaxes(showgrid=False, zeroline=False, showticklabels=True, tickangle=0, tickfont_size=11)
    for row, name in ((1, "Difference"), (2, "Extra between phases")):
        figure.update_yaxes(title=f"<b>{name}</b>", row=row, col=1)
    figure.update_layout(height=680, font=font, plot_bgcolor="white", margin=dict(l=90, r=10, t=40, b=40))
    return figure


def wording(name):
    """A metric's name that is clear without its heading."""
    text = label(name)
    if block(name) == "Hub turnover":
        return "Turnover of " + text[0].lower() + text[1:]
    return f"{text} in {name[10:].split('/')[0].replace('_', '-')} hubs" if block(name) == "Hub composition" else text


def flat(values):
    """Share of the checkpoints in which each metric has its most common value."""
    return pd.Series({c: v.round(9).value_counts(normalize=True).iloc[0] for c, v in values.items()})


def progression(phases):
    """(how often one kind of phase directly follows another, every pair of kinds in its usual direction with the most frequent first)."""
    d = phases.drop_duplicates(["task", "model", "phase"]).sort_values("phase")
    follows = d.assign(then=d.groupby(["task", "model"]).kind.shift(-1)).dropna(subset="then").groupby(["kind", "then"]).size().to_dict()
    pairs = [(a, b) if follows.get((a, b), 0) >= follows.get((b, a), 0) else (b, a) for a, b in combinations(KINDS, 2)]
    return follows, sorted(pairs, key=lambda v: -follows.get(v, 0))


def drivers(table, random, show, font, constant, steps):
    """One row per metric: its difference inside each kind of phase, and between two kinds, the usual steps of training first. All use
    the unit of all metrics together, so that the average of a column over all metrics is the number in the grids. The 15 metrics are
    chosen from the usual steps, or from every pair if there is none. `constant` comes from `flat` and `steps` from `progression`."""
    d, (follows, pairs) = table[~table.group.isin(GROUPS)], steps
    both = [(a, b) for a, b in pairs if d[(d.a == a) & (d.b == b)].extra.notna().any()]
    if not both:
        return None
    cells = {k: d.set_index(["group", "a", "b"])[k].unstack(["a", "b"]) for k in ("distance", "extra", "low", "high", "swapped", "shift")}
    same = [(k, k) for k in KINDS if cells["distance"][k, k].notna().any()]
    usual = [v for v in both if follows.get(v, 0) >= USUAL]
    order = (cells["extra"][usual or both].mean(axis=1) if show not in ("alike", "moving") else -cells["distance"][usual or both].mean(axis=1)).sort_values(ascending=False).index
    order = order[constant[order] <= .5] if show == "moving" else order
    order = order if show == "all" else order[:15]
    panels = [v for v in (("Inside one kind of phase", same), ("Between phases: usual steps", usual), ("Rare steps and jumps", [v for v in both if v not in usual])) if v[1]]
    figure = make_subplots(1, len(panels), horizontal_spacing=.018, shared_yaxes=True, column_widths=[len(v) for _, v in panels], column_titles=[f"<b>{v}</b>" for v, _ in panels])
    rows, say = [wording(n) for n in order], lambda v: "–" if np.isnan(v) else f"{v:.2f}".replace("-0.00", "0.00")
    for col, (_, chosen) in enumerate(panels, 1):
        inside = chosen is same
        value = {k: (cells[k].loc[order, chosen] / (1 if k == "shift" else random)).to_numpy(float) for k in cells}
        z, up = value["distance" if inside else "extra"], np.where(value["shift"] > 0, "↑", "↓")
        names = [a if inside else f"{a} →<br>{b}<br>{follows.get((a, b), 0) or 'never'}{'×' if (a, b) in follows else ''}" for a, b in chosen]
        words = [[f"<b>{row}</b><br>same value in {constant[n]:.0%} of the checkpoints<br>" + (f"{a}, difference inside this kind {say(z[i, j])}" if inside else
                  f"{a} → {b.lower()}: difference {say(z[i, j])}" + ("" if np.isnan(value["low"][i, j]) else f"<br>95% interval {say(value['low'][i, j])} to {say(value['high'][i, j])}")
                  + f"<br>with another task's phases {say(value['swapped'][i, j])}<br>{'higher' if up[i, j] == '↑' else 'lower'} in {b.lower()} than in {a.lower()}")
                  for j, (a, b) in enumerate(chosen)] for i, (n, row) in enumerate(zip(order, rows))]
        shown = [["" if np.isnan(v) else say(v) + ("" if inside or v < .1 else f" {up[i, j]}") for j, v in enumerate(line)] for i, line in enumerate(z)]
        figure.add_heatmap(z=z, x=names, y=rows, zmin=0, zmax=2, colorscale=APART, showscale=False, xgap=2, ygap=2, text=shown, texttemplate="%{text}", textfont_size=12,
                           customdata=words, hoverongaps=False, hovertemplate="%{customdata}<extra></extra>", row=1, col=col)
    figure.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    figure.update_xaxes(showgrid=False, zeroline=False, tickangle=0, tickfont_size=11, side="top")
    figure.for_each_annotation(lambda v: v.update(yshift=50), selector=dict(yref="paper"))
    figure.update_layout(height=125 + 28 * len(rows), font=font, plot_bgcolor="white", margin=dict(l=300, r=10, t=95, b=10))
    return figure


def shares(table, pairs):
    """For every two kinds, how much of the difference comes from each category."""
    d = table[~table.group.isin(GROUPS) & (table.a != table.b)].assign(part=lambda v: v.group.map(block))
    total = d.groupby(["a", "b", "part"]).extra.sum(min_count=1).unstack()
    cell = lambda tag, v: tag(v, style=dict(textAlign="left", padding="4px 24px 4px 0"))
    count = d.groupby("part").group.nunique()
    rows = [[f"{a} → {b.lower()}", *(f"{total.loc[(a, b), g] / total.loc[(a, b)].sum():.0%}" for g in GROUPS[1:])]
            for a, b in pairs if total.loc[(a, b)].notna().any() and total.loc[(a, b)].min() >= 0 and total.loc[(a, b)].sum() > .05 * count.sum()]
    return html.Table([html.Tr([cell(html.Th, h) for h in ("Share of the difference from", *(f"{g} ({count[g]} metrics, {count[g] / count.sum():.0%})" for g in GROUPS[1:]))]),
                       *(html.Tr([cell(html.Td, v) for v in row]) for row in rows)], style=dict(margin="6px 0")) if rows else None


def transitions(changes, phases):
    """The clear changes with the two kinds of phase, `a` then `b`, that each transition joins."""
    d = phases.drop_duplicates(["task", "model", "phase"]).sort_values("phase")
    d = d.assign(a=d.groupby(["task", "model"]).kind.shift(1)).rename(columns=dict(kind="b"))
    return changes.merge(d[["task", "model", "phase", "a", "b"]], on=["task", "model", "phase"], validate="many_to_one")


def counted(moves, form):
    """Per step and metric: the cases with a clear change up and down, and those long enough to be tested (`of`)."""
    d = moves.assign(up=moves[form] > 0, down=moves[form] < 0, of=moves[f"p_{form}"].notna())
    return d.groupby(["a", "b", "metric"])[["up", "down", "of"]].sum()


def common(moves, form, everything, follows, tasks, font):
    """How many settings show each clear change at each step from one phase to the next. (figure or None, number of metrics left out)."""
    count = counted(moves, form)
    steps = sorted({v[:2] for v in count.index[count.of > 0]}, key=lambda v: (-follows.get(v, 0), KINDS.index(v[0]), KINDS.index(v[1])))
    if not steps:
        return None, 0
    usual = [v for v in steps if follows.get(v, 0) >= USUAL]
    wide = {k: count[k].unstack(["a", "b"])[steps] for k in ("up", "down", "of")}
    most, of = np.maximum(wide["up"], wide["down"])[usual or steps], wide["of"][usual or steps]
    most = most.where(most >= min(2, of.to_numpy().max()), 0)  # one case is not common, unless every step has only one
    top = (most / of.where(of > 0)).max(axis=1).fillna(0)
    listed = top.index if everything else top.index[top >= COMMON]
    if not len(listed):
        return None, len(top)
    lower = lambda v: v[0].lower() + v[1:]
    ways = lambda n: [named(n, w)[0] if form == "level" else FORM[form, w][0] for w in (1, -1)]
    both = lambda n: "↑ {}, ↓ {}".format(*map(lower, ways(n)))
    lines = []  # (metric or None for a heading, text)
    for g in GROUPS[1:]:
        inside = sorted((n for n in listed if block(n) == g), key=lambda n: -top[n])
        if inside:
            own = form == "level" and g == "Topology"  # these names differ from metric to metric
            lines += [(None, f"<b>{g}</b>" + ("" if own else f" ({both(inside[0])})")), *((n, wording(n) + (f": {both(n)}" if own else "")) for n in inside)]
    panels = [v for v in (("Usual steps", usual), ("Rare steps", [v for v in steps if v not in usual])) if v[1]]
    figure = make_subplots(1, len(panels), horizontal_spacing=.015, shared_yaxes=True, column_widths=[len(v) for _, v in panels], column_titles=[f"<b>{v}</b>" for v, _ in panels])
    cases = {v: d for v, d in moves[moves[form] != 0].groupby(["a", "b", "metric"])}
    tested = {v: d for v, d in moves[moves[f"p_{form}"].notna()].drop_duplicates(["task", "model", "phase"]).groupby(["a", "b"])}
    for col, (_, chosen) in enumerate(panels, 1):
        z, text, words = (np.full((len(lines), len(chosen)), v, dtype=object) for v in (np.nan, "", ""))
        for i, (n, line) in enumerate(lines):
            for j, v in enumerate(chosen):
                if n is None or not wide["of"].loc[n, v]:
                    continue
                up, down, of = (int(wide[k].loc[n, v]) for k in ("up", "down", "of"))
                z[i, j] = (up - down) / of
                marks = sorted((m for m in ((up, "↑"), (down, "↓")) if m[0]), reverse=True)
                text[i, j] = " ".join(f"{w}{k}" for k, w in marks) or "·"
                say = [f"<b>{wording(n)}</b><br>{v[0]} → {lower(v[1])}, {of} case{'s' * (of > 1)} tested"]
                for way, k in ((1, up), (-1, down)):
                    if k:
                        found = cases[(*v, n)]
                        found = found[np.sign(found[form]) == way]
                        parts = lambda by, name: ", ".join(f"{name(x)} {c}/{tested[v][by].eq(x).sum()}" for x, c in found[by].value_counts(sort=False).items())
                        say += [f"<b>{ways(n)[0 if way > 0 else 1]}: {k} of {of}</b> ({named(n, way)[1] if form == 'level' else FORM[form, way][2]})",
                                "by task: " + parts("task", lambda x: tasks.get(x, x)), "by size: " + parts("model", lambda x: x.removeprefix("pythia-"))]
                words[i, j] = "<br>".join(say) if up or down else say[0] + "<br>no clear change"
        names = [f"{a} →<br>{b}<br>{len(tested[a, b])}×" for a, b in chosen]
        figure.add_heatmap(z=z.astype(float), x=names, y=list(range(len(lines))), zmin=-1, zmax=1, colorscale=TURN, showscale=False, xgap=2, ygap=2, text=text, texttemplate="%{text}",
                           textfont_size=12, customdata=words, hoverongaps=False, hovertemplate="%{customdata}<extra></extra>", row=1, col=col)
    figure.update_yaxes(autorange="reversed", showgrid=False, zeroline=False, tickvals=list(range(len(lines))), ticktext=[v for _, v in lines])
    figure.update_xaxes(showgrid=False, zeroline=False, tickangle=0, tickfont_size=11, side="top", type="category")
    figure.for_each_annotation(lambda v: v.update(yshift=50), selector=dict(yref="paper"))
    figure.update_layout(height=125 + 26 * len(lines), font=font, plot_bgcolor="white", margin=dict(l=400, r=10, t=95, b=10))
    return figure, len(top) - len(listed)


def means(points, share):
    """How much of each component differs between phases, sizes and tasks."""
    cell = lambda tag, v: tag(v, style=dict(textAlign="left", padding="4px 24px 4px 0"))
    part = lambda c, by: f"{points[c].groupby(points[by]).transform('mean').var() / points[c].var():.0%}" if points[by].nunique() > 1 else "fixed"
    rows = [[f"Component {i}", f"{v:.0%}", *(part(f"c{i}", by) for by in ("kind", "model", "task"))] for i, v in enumerate(share, 1)]
    return html.Table([html.Tr([cell(html.Th, h) for h in ("", "Share of all variation", "Explained by the phase", "Explained by model size", "Explained by the task")]),
                       *(html.Tr([cell(html.Td, v) for v in row]) for row in rows)], style=dict(margin="6px 0"))


def strongest(weights, share, names):
    """The metrics that weigh most in the first two components."""
    lines = []
    for i in range(2):
        top = np.argsort(-np.abs(weights[i]))[:6]
        words = [f"{wording(names[k])[0].lower()}{wording(names[k])[1:]} {'↑' if weights[i][k] > 0 else '↓'}" for k in top]
        lines.append(html.Li([html.B(f"Component {i + 1}: "), "; ".join(words)]))
    return html.Div(["Metrics that weigh most (↑ grows and ↓ shrinks along the component):", html.Ul(lines, style=dict(margin="4px 0"))], style=dict(margin="10px 0"))


def build(folder, tasks, colors, font, models=()):
    folder = place(folder)
    default_model = "pythia-1b" if "pythia-1b" in models else next(iter(models), None)
    chart = lambda f: dcc.Graph(figure=f, config=dict(displayModeBar=False))
    h2 = lambda text: html.H2(text, style=dict(fontSize=22, marginTop=30))
    soft = lambda text: html.P(text, style=dict(color=SOFT))

    def content(tab):
        if tab != "between":
            return None
        files = [folder / f for f in ("graph_between.parquet", "graph_checkpoints.parquet", "graph_series.parquet", "graph_similarity.json")]
        if not all(f.exists() for f in files):
            return MISSING
        return [html.Div([html.Div([html.B("Aggregation"), dcc.RadioItems([dict(label=v, value=k) for k, v in TOGETHER.items()], "none", id="b-over", inline=True, labelStyle=dict(marginRight=22), inputStyle=dict(marginRight=6))]),
                          html.Div([html.Label(["Model size", dcc.Dropdown([dict(label=m, value=m) for m in models], default_model, id="b-model", clearable=False, style=dict(width=180))], id="b-model-box"),
                                    html.Label(["Task", dcc.Dropdown([dict(label=v, value=k) for k, v in tasks.items()], "ioi", id="b-task", clearable=False, style=dict(width=220))], id="b-task-box")],
                                   style=dict(display="flex", gap=16, flexWrap="wrap", marginTop=8))],
                         style=dict(position="sticky", top=0, zIndex=20, background="white", padding="10px 0", borderBottom="1px solid #dfe1e8")),
                h2("1. Every checkpoint on its own: groups, or a path?"),
                html.P("Each dot is one checkpoint of one setting. The components come from the graph metrics alone, with every checkpoint counted equally; the phase only sets the colour. "
                       "They are computed again from the settings chosen above. The outlined line is the path through training, averaged over those settings, with a few steps marked. Its colour is the phase that most of the checkpoints behind each point are in."),
                html.Div(id="b-single"),
                soft("A principal component analysis; its components change with the selection. Any gradual drift draws an arch on components 1 and 2, so a bend alone does not mean a turning point. Checkpoints before step 1,000 are much closer together in training, which lowers hub turnover there."),
                h2("2. The numbers: within and across phases"),
                html.Div(id="b-grid"),
                soft("Darker always means more different. Top: Wasserstein distance between the metrics' distributions; 0 is identical and 1 is as different as two phases picked at random from all settings. "
                     "Bottom: how much more graphs from two kinds of phase differ than graphs of the same kind (the outlined diagonal); 0 means that the two kinds cannot be told apart. "
                     "Hover for the number of pairs, the 95% interval (whole sizes drawn again, or tasks if there is one size) and the control: the extra difference when each task is given the phases of another task of the same model."),
                h2("3. Which metrics make phases alike or different?"),
                dcc.RadioItems([dict(label=v, value=k) for k, v in SHOW.items()], "apart", id="b-show", inline=True, labelStyle=dict(marginRight=22), inputStyle=dict(marginRight=6)),
                html.Div(id="b-drivers"),
                soft("Darker always means more different. Left: how much a metric differs inside one kind of phase, between the settings compared (or between the two halves of a phase in a single setting); 0 is identical, 1 is as different as two phases picked at random. "
                     "Middle and right: how much more it differs between two kinds of phase; 0 means they cannot be told apart. The steps are ordered by how often one phase directly follows the other in the 50 settings (45× means 45 times); the last ones are rare, or never happen directly. "
                     "Averaged over all metrics, a column gives the number for all metrics in section 2 (left: the outlined diagonal; middle and right: the bottom row). The 15 metrics are chosen from the usual steps only. "
                     "↑ means higher after the step, ↓ lower. Some metrics look alike everywhere only because they are flat, such as the share of a component type that is almost never a hub. The third choice leaves out those with one single value in more than half of the checkpoints shown."),
                h2("4. What usually changes at each step?"),
                html.P("Section 3 compares settings with each other. Here each setting is compared with itself, from one phase to the next, and the cells count in how many cases the change is clear."),
                dcc.RadioItems([dict(label=v, value=k) for k, v in KIND_OF_CHANGE.items()], "level", id="b-form", inline=True, labelStyle=dict(marginRight=22), inputStyle=dict(marginRight=6)),
                dcc.RadioItems([dict(label="Common changes only", value="common"), dict(label="All metrics", value="all")], "common", id="b-rows", inline=True, style=dict(marginTop=6), labelStyle=dict(marginRight=22), inputStyle=dict(marginRight=6)),
                html.Div(id="b-common"),
                soft("Orange and ↑: up; blue and ↓: down; darker means a larger share of the cases, and a pale cell with two numbers means that settings disagree. The number under each step is how often it could be tested here: a level needs 3 checkpoints in both phases, fluctuation 5 and drift 8, so the short fast rises often drop out of the last two. "
                     f"Common: at least {COMMON:.0%} of the cases of one usual step, and at least 2 cases if there are several settings. Hover to see which tasks and sizes show the change. "
                     "A clear change is large and passes a test corrected for the number of questions asked in its setting; long phases make changes easier to detect, so compare counts within a column rather than across columns. One or two cases can be chance. The counts do not show that the score's phases cause the change: the graph also drifts throughout training."),
                h2("5. Does the graph change before the score?"),
                html.P("Both are placed on their own way from start (0%, average of steps 0 to 8) to end (100%, average of the last 20 checkpoints). Left: the way over training. Right: the step at which each is halfway, one dot per setting with a fast rise."),
                html.Div(id="b-lead"),
                soft("The graph's way is measured along the straight line between its start and its end, with every metric counted equally. Several settings: the lines are medians and the bands hold the middle half of the settings. Right: settings outside the selection are pale, larger symbols are larger models, and dots below the diagonal have the graph first (dots are moved slightly so that they do not hide each other; hover for the exact steps). "
                     "The fast rise begins where the score starts to move, so a score near 0% there is expected; what matters is how far the graph already is. An earlier change does not show that the graph causes the score to rise: it can be general early training, which all tasks of a model share.")]

    @lru_cache(4)
    def read(changed):
        points, series = pd.read_parquet(folder / "graph_checkpoints.parquet"), pd.read_parquet(folder / "graph_series.parquet")
        if not (points[["task", "model", "step"]].to_numpy() == series[["task", "model", "step"]].to_numpy()).all():
            raise ValueError("graph_checkpoints and graph_series do not match")
        return points, series.drop(columns=["task", "model", "step", "score"])

    def title(over, model, task):
        return f"{'All tasks' if over in ('tasks', 'both') else tasks.get(task, task)}, {'all sizes' if over in ('sizes', 'both') else model}"

    @lru_cache(4)
    def stored(changed):
        return pd.read_parquet(folder / "graph_between.parquet"), {g: v["any two"] for g, v in json.loads((folder / "graph_similarity.json").read_text()).items() if g in GROUPS}

    def chosen(over, model, task):
        table, random = stored(stamp(folder / "graph_between.parquet"))
        return table[(table.over == over) & (table.model == ("" if over in ("sizes", "both") else model)) & (table.task == ("" if over in ("tasks", "both") else task))], random

    def by_metric(over, model, task, show):
        table, random = chosen(over, model, task)
        points, values = read(stamp(folder / "graph_checkpoints.parquet"))
        at = ((points.model == model) | (over in ("sizes", "both"))) & ((points.task == task) | (over in ("tasks", "both")))
        steps = progression(pd.read_parquet(folder / "graph_phases.parquet", columns=["task", "model", "phase", "kind"]))
        figure = drivers(table, random[GROUPS[0]], show, font, flat(values[at]), steps)
        return [html.P(html.B(title(over, model, task))), chart(figure) if figure else "Every phase but one is too short to compare within itself.", shares(table, steps[1])]

    @lru_cache(4)
    def moved(changed):
        phases = pd.read_parquet(folder / "graph_phases.parquet", columns=["task", "model", "phase", "kind"])
        return transitions(pd.read_parquet(folder / "graph_changes.parquet"), phases), progression(phases)[0]

    def at_each_step(over, model, task, form, rows):
        if not (folder / "graph_changes.parquet").exists():
            return MISSING
        moves, follows = moved(stamp(folder / "graph_changes.parquet"))
        moves = moves[((moves.model == model) | (over in ("sizes", "both"))) & ((moves.task == task) | (over in ("tasks", "both")))]
        figure, left = common(moves, form, rows == "all", follows, tasks, font)
        if figure is None:
            return [html.P(html.B(title(over, model, task))), "No common change here." if left else "No phases here are long enough to test this."]
        return [html.P([html.B(title(over, model, task) + ". "), f"{left} metrics without a common change are not listed." if left else "All metrics are listed."]), chart(figure)]

    @lru_cache(4)
    def way(changed):
        phases = pd.read_parquet(folder / "graph_phases.parquet", columns=[*KEYS, "phase", "first", "first_step", "end_step", "kind"]).drop_duplicates([*KEYS, "phase"])
        table = progress(pd.read_parquet(folder / "graph_series.parquet"))
        return table, phases, halves(table, phases)

    def which_first(over, model, task):
        table, phases, half = way(stamp(folder / "graph_series.parquet"))
        pick = lambda d: d[((d.model == model) | (over in ("sizes", "both"))) & ((d.task == task) | (over in ("tasks", "both")))]
        shown, ahead = pick(table), pick(half).dropna(subset=["graph", "score"])
        first, many = int((ahead.graph < ahead.score).sum()), len(ahead) > 1
        say = "No fast rise here, so this setting has no dot." if ahead.empty else (
            f"{'In ' + str(first) + ' of ' + str(len(ahead)) + ' settings with a fast rise the graph is halfway before the score. ' if many else ''}"
            f"Halfway: graph at step {ahead.graph.median():,.0f}, score at step {ahead.score.median():,.0f}. When the fast rise begins, the graph has gone {ahead.graph_at_rise.median():.0%} of its way, the score {ahead.score_at_rise.median():.0%}{' (medians)' if many else ''}.")
        return [html.P([html.B(title(over, model, task) + ". "), say]),
                html.Div([html.Div(chart(curves(shown, pick(phases), colors, font)), style=dict(flex="3 1 520px", minWidth=0)), html.Div(chart(dots(half, pick(half), tasks, models, font)), style=dict(flex="2 1 380px", minWidth=0))], style=dict(display="flex", gap=20, flexWrap="wrap"))]

    def pairs(over, model, task):
        table, random = chosen(over, model, task)
        how = dict(none="The phases of this one setting are compared with each other. The outlined diagonal compares the first and the second half of the same phase; it is empty below 4 checkpoints.",
                   sizes="Every pair of different sizes of this task is compared. The outlined diagonal is the same kind of phase in two sizes.",
                   tasks="Every pair of different tasks of this size is compared. The outlined diagonal is the same kind of phase in two tasks.",
                   both="Every pair of different settings is compared, whatever their size and task. The outlined diagonal is the same kind of phase in two settings.")[over]
        return [html.P([html.B(title(over, model, task) + ". "), how, " Darker is more different. Empty cells: no such phase here."]), chart(grids(table, random, font))]

    def one(over, model, task):
        sizes, every_task = over in ("sizes", "both"), over in ("tasks", "both")
        points, values = read(stamp(folder / "graph_checkpoints.parquet"))
        at = ((points.model == model) | sizes) & ((points.task == task) | every_task)
        place, share, weights = principal(values[at].to_numpy(float))
        shown = points[at].assign(**{f"c{i + 1}": v for i, v in enumerate(place.T)})
        for i in range(4):  # training runs from left to right and upwards
            if shown[f"c{i + 1}"][shown.step <= 512].mean() > 0:
                shown[f"c{i + 1}"], weights[i] = -shown[f"c{i + 1}"], -weights[i]
        count = len(shown[["task", "model"]].drop_duplicates())
        head = f"{title(over, model, task)}: {count} setting{'s' * (count > 1)}, {len(shown):,} checkpoints"
        return [html.B(head), chart(single_maps(shown, share, colors, tasks, font)), means(shown, share), strongest(weights, share, list(values))]

    def menus(over):  # a menu that the aggregation makes irrelevant is hidden
        return [dict(display="none") if over in (which, "both") else {} for which in ("sizes", "tasks")]

    def register(app):
        fixed = getattr(app, "app", app)  # another network must not reset the choices on the page
        fixed.callback(Output("b-content", "children"), Input("tab", "value"))(content)
        app.callback(Output("b-single", "children"), Input("b-over", "value"), Input("b-model", "value"), Input("b-task", "value"))(one)
        app.callback(Output("b-grid", "children"), Input("b-over", "value"), Input("b-model", "value"), Input("b-task", "value"))(pairs)
        app.callback(Output("b-drivers", "children"), Input("b-over", "value"), Input("b-model", "value"), Input("b-task", "value"), Input("b-show", "value"))(by_metric)
        app.callback(Output("b-common", "children"), Input("b-over", "value"), Input("b-model", "value"), Input("b-task", "value"), Input("b-form", "value"), Input("b-rows", "value"))(at_each_step)
        app.callback(Output("b-lead", "children"), Input("b-over", "value"), Input("b-model", "value"), Input("b-task", "value"))(which_first)
        fixed.callback(Output("b-model-box", "style"), Output("b-task-box", "style"), Input("b-over", "value"))(menus)

    layout = html.Div([html.H1("How similar are graphs within a phase, and across phases?", style=dict(fontSize=32, margin="20px 0 8px")), html.Div(id="b-content")])
    return layout, register
