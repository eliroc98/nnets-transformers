"""Page: how alike are graphs within one kind of phase and across kinds. Reads graph_between, graph_map and graph_similarity."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from .between import TRANSITION
from .graph import GROUPS, KINDS

INK, SOFT, GREY = "#14110f", "#5c5f6b", "#c3c6d0"
MARKED = [0, 512, 1000, 3000, 10000, 143000]  # steps named on the average path
SYMBOLS = dict(zip(KINDS, ["circle", "diamond", "triangle-up", "square", "x"]))
SCALE = [[0, "#c92a0c"], [.35, "#ee8a66"], [.7, "#fbdccf"], [1, "#f6f7fa"]]  # red: alike
MISSING = "No results yet. Run the graph command first."


def box(figure, i, j, share, **place):
    look = dict(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor="#eceef3", showline=True, linecolor="#dfe1e8", mirror=True, title_standoff=6)
    figure.update_xaxes(title=f"component {i} ({share[i - 1]:.0%})", **look, **place)
    figure.update_yaxes(title=f"component {j} ({share[j - 1]:.0%})", **look, **place)


def single_maps(points, share, colors, tasks, font):
    """Every checkpoint of every setting, on every pair of the first four components, and the average path through training."""
    figure = make_subplots(2, 3, horizontal_spacing=.05, vertical_spacing=.1)
    points = points.sample(frac=1, random_state=0)  # so that no setting is always on top
    settings = points.groupby("step").size()
    path = points.groupby("step")[[f"c{i}" for i in range(1, 5)]].mean().loc[settings[settings == settings.max()].index]  # steps that every setting has
    marked = [v for v in MARKED if v in path.index]
    name = lambda v: f"{v // 1000}k" if v >= 1000 else str(v)
    for n, (i, j) in enumerate(combinations(range(1, 5), 2)):
        place, x, y = dict(row=n // 3 + 1, col=n % 3 + 1), f"c{i}", f"c{j}"
        for kind in [TRANSITION, *reversed(KINDS)]:
            d = points[points.kind == kind]
            figure.add_scattergl(x=d[x].round(2), y=d[y].round(2), name=kind, legendgroup=kind, showlegend=n == 0, legendrank=[*KINDS, TRANSITION].index(kind), mode="markers", opacity=.5,
                                 marker=dict(size=5 if kind in ("Start", "Fast rise") else 4, color=colors.get(kind, GREY)),
                                 text=[f"{tasks.get(t, t)}, {m}, step {v:,}" for t, m, v in zip(d.task, d.model, d.step)], hovertemplate="%{text}<extra>" + kind + "</extra>", **place)
        figure.add_scatter(x=path[x], y=path[y], name="average path", legendgroup="path", showlegend=n == 0, legendrank=9, mode="lines", line=dict(color=INK, width=2), hoverinfo="skip", **place)
        figure.add_scatter(x=path.loc[marked, x], y=path.loc[marked, y], mode="markers", marker=dict(size=8, color=INK, line=dict(color="white", width=1.5)), showlegend=False, legendgroup="path",
                           text=[f"average at step {v:,}" for v in marked], hovertemplate="%{text}<extra></extra>", **place)
        for v in marked:
            figure.add_annotation(x=path.loc[v, x], y=path.loc[v, y], text=f"<b>{name(v)}</b>", showarrow=False, yshift=13, font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,.75)", borderpad=1, **place)
        box(figure, i, j, share, **place)
    figure.update_layout(height=860, font=font, plot_bgcolor="white", margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", itemsizing="constant"))
    return figure


def grids(table, font):
    """Two rows of kinds x kinds grids, one column per metric group."""
    figure = make_subplots(2, len(GROUPS), horizontal_spacing=.025, vertical_spacing=.12, shared_yaxes=True, shared_xaxes=True, column_titles=[f"<b>{g}</b>" for g in GROUPS])
    for row, (what, top) in enumerate((("distance", 1.2), ("extra", .85)), 1):
        for c, g in enumerate(GROUPS, 1):
            d = table[table.group == g].set_index(["a", "b"])
            z = d[what].unstack().loc[KINDS, KINDS].to_numpy()
            more = np.dstack([d[k].unstack().loc[KINDS, KINDS].to_numpy() for k in ("distance", "extra", "low", "high", "swapped", "pairs")])
            text = [["" if what == "extra" and i == j else f"{z[i, j]:.2f}".replace("-0.00", "0.00") for j in range(len(KINDS))] for i in range(len(KINDS))]
            shown = np.where(np.eye(len(KINDS), dtype=bool), np.nan, z) if what == "extra" else z
            figure.add_heatmap(z=shown, x=KINDS, y=KINDS, zmin=0, zmax=top, colorscale=SCALE, showscale=False, xgap=2, ygap=2, customdata=more, row=row, col=c,
                               hovertemplate="%{y} and %{x}<br>distance %{customdata[0]:.2f}<br>extra %{customdata[1]:.2f} (%{customdata[2]:.2f} to %{customdata[3]:.2f})"
                                             "<br>extra with another task's phases %{customdata[4]:.2f}<br>%{customdata[5]} pairs<extra></extra>")
            for i, y in enumerate(KINDS):
                for j, x in enumerate(KINDS):
                    if text[i][j]:
                        figure.add_annotation(x=x, y=y, text=text[i][j], showarrow=False, row=row, col=c,
                                              font=dict(size=13, color="white" if z[i, j] < .22 * top else INK))
                if what == "distance":
                    figure.add_shape(type="rect", x0=i - .48, x1=i + .48, y0=i - .48, y1=i + .48, line=dict(color=INK, width=2), row=row, col=c)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(showgrid=False, showticklabels=True, tickangle=0, tickfont_size=11)
    for row, name in ((1, "Distance"), (2, "Extra distance")):
        figure.update_yaxes(title=f"<b>{name}</b>", row=row, col=1)
    figure.update_layout(height=680, font=font, plot_bgcolor="white", margin=dict(l=90, r=10, t=40, b=40))
    return figure


def maps(points, share, colors, tasks, font):
    """Every pair of the first four components, all kinds together; bigger dots are bigger models."""
    pairs = list(combinations(range(1, 5), 2))
    figure = make_subplots(2, 3, horizontal_spacing=.05, vertical_spacing=.1)
    order = sorted(points.model.unique(), key=lambda m: float(m[7:-1]) * (1000 if m[-1] == "b" else 1))
    size = points.model.map({m: 5 + 1.1 * i for i, m in enumerate(order)})
    for n, (i, j) in enumerate(pairs):
        place = dict(row=n // 3 + 1, col=n % 3 + 1)
        for kind in KINDS:
            at = points.kind == kind
            d = points[at]
            figure.add_scatter(x=d[f"c{i}"], y=d[f"c{j}"], name=kind, legendgroup=kind, showlegend=n == 0, mode="markers", opacity=.8,
                               marker=dict(size=size[at], color=colors[kind], symbol=SYMBOLS[kind], line=dict(color="white", width=1)),
                               text=[f"{tasks.get(t, t)}, {m}<br>steps {v}" for t, m, v in zip(d.task, d.model, d.steps)], hovertemplate="%{text}<extra>" + kind + "</extra>", **place)
        box(figure, i, j, share, **place)
    figure.update_layout(height=860, font=font, plot_bgcolor="white", margin=dict(l=40, r=10, t=40, b=40),
                         legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", itemsizing="constant"))
    return figure


def means(points, share):
    """How much of each component differs between phases, sizes and tasks."""
    cell = lambda tag, v: tag(v, style=dict(textAlign="left", padding="4px 24px 4px 0"))
    part = lambda c, by: points[c].groupby(points[by]).transform("mean").var() / points[c].var()
    rows = [[f"Component {i}", f"{v:.0%}", *(f"{part(f'c{i}', by):.0%}" for by in ("kind", "model", "task"))] for i, v in enumerate(share, 1)]
    return html.Table([html.Tr([cell(html.Th, h) for h in ("", "Share of all variation", "Explained by the phase", "Explained by model size", "Explained by the task")]),
                       *(html.Tr([cell(html.Td, v) for v in row]) for row in rows)], style=dict(margin="6px 0"))


def build(folder, tasks, colors, font):
    folder = Path(folder)
    chart = lambda f: dcc.Graph(figure=f, config=dict(displayModeBar=False))
    h2 = lambda text: html.H2(text, style=dict(fontSize=22, marginTop=30))
    soft = lambda text: html.P(text, style=dict(color=SOFT))

    def content(tab):
        if tab != "between":
            return None
        files = [folder / f for f in ("graph_between.parquet", "graph_map.parquet", "graph_similarity.json", "graph_checkpoints.parquet")]
        if not all(f.exists() for f in files):
            return MISSING
        saved, single = json.loads(files[2].read_text()), pd.read_parquet(files[3])
        share = saved["map"]
        return [h2("1. The map: do graphs of the same phase sit together?"),
                html.P("Each dot is the graph of one setting in one kind of phase, described by all metrics. Dots close together are alike, and bigger dots are bigger models. Every panel shows two of the first four components. Select a phase in the legend to hide it; double-click to see it alone."),
                chart(maps(pd.read_parquet(files[1]), share, colors, tasks, font)),
                means(pd.read_parquet(files[1]), share),
                soft(f"The four components show {sum(share):.0%} of the variation together. Use the grids below for exact comparisons."),
                h2("2. Every checkpoint on its own: groups, or a path?"),
                html.P("Each dot is one checkpoint of one setting. The components come from the graph metrics alone, with every checkpoint counted equally; the phase only sets the colour. "
                       "The black line is the average over all settings, with a few training steps marked."),
                chart(single_maps(single, saved["checkpoints"], colors, tasks, font)), means(single, saved["checkpoints"]),
                soft("A principal component analysis, so its components are not the same as in the map above. Checkpoints before step 1,000 are much closer together in training, which lowers hub turnover there."),
                h2("3. The numbers: within and across phases"),
                html.P("Different tasks of the same model size are compared, because size changes the graph most. Redder is more alike."),
                chart(grids(pd.read_parquet(files[0]), font)),
                soft("Top: mean Wasserstein distance. The outlined diagonal is the same kind of phase in different tasks. 1 is one standard deviation of a metric over all settings and phases. "
                     "Bottom: how much further apart two kinds are than graphs of the same kind; 0 means they cannot be told apart. "
                     "Hover for the 95% interval (whole sizes resampled) and for the control: the same number when each task is given the phases of another task of the same model.")]

    layout = html.Div([html.H1("How similar are graphs within a phase, and across phases?", style=dict(fontSize=32, margin="20px 0 8px")), html.Div(id="b-content")])
    return layout, lambda app: app.callback(Output("b-content", "children"), Input("tab", "value"))(content)
