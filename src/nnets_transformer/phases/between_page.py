"""Page: how alike are graphs within one kind of phase and across kinds. Reads graph_between, graph_map and graph_similarity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from .graph import GROUPS, KINDS

INK, SOFT = "#14110f", "#5c5f6b"
SCALE = [[0, "#c92a0c"], [.35, "#ee8a66"], [.7, "#fbdccf"], [1, "#f6f7fa"]]  # red: alike
MISSING = "No results yet. Run the graph command first."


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


def small_maps(points, colors, tasks, font):
    """The same map once per kind, with that kind in colour; bigger dots are bigger models."""
    figure = make_subplots(1, len(KINDS), horizontal_spacing=.01, shared_yaxes=True, shared_xaxes=True)
    order = sorted(points.model.unique(), key=lambda m: float(m[7:-1]) * (1000 if m[-1] == "b" else 1))
    size = points.model.map({m: 5 + 1.3 * i for i, m in enumerate(order)})
    for c, kind in enumerate(KINDS, 1):
        at = points.kind == kind
        figure.add_scatter(x=points.x[~at], y=points.y[~at], mode="markers", marker=dict(size=size[~at], color="#dfe1e8"), hoverinfo="skip", row=1, col=c)
        d = points[at]
        figure.add_scatter(x=d.x, y=d.y, mode="markers", marker=dict(size=size[at], color=colors[kind], line=dict(color="white", width=1)), row=1, col=c,
                           text=[f"{tasks.get(t, t)}, {m}<br>steps {s}" for t, m, s in zip(d.task, d.model, d.steps)], hovertemplate="%{text}<extra>" + kind + "</extra>")
        figure.add_annotation(x=.5, xref="x domain", y=1, yref="y domain", yanchor="bottom", yshift=6, showarrow=False, text=f"<b>{kind}</b> ({at.sum()} settings)", row=1, col=c)
    figure.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, showline=True, linecolor="#dfe1e8", mirror=True)
    figure.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, showline=True, linecolor="#dfe1e8", mirror=True)
    figure.update_yaxes(range=[points.y.min() - .12, points.y.max() + .12])
    figure.update_layout(height=300, showlegend=False, font=font, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10))
    return figure


def build(folder, tasks, colors, font):
    folder = Path(folder)
    chart = lambda f: dcc.Graph(figure=f, config=dict(displayModeBar=False))
    h2 = lambda text: html.H2(text, style=dict(fontSize=22, marginTop=30))
    soft = lambda text: html.P(text, style=dict(color=SOFT))

    def content(tab):
        if tab != "between":
            return None
        files = [folder / f for f in ("graph_between.parquet", "graph_map.parquet", "graph_similarity.json")]
        if not all(f.exists() for f in files):
            return MISSING
        share = json.loads(files[2].read_text()).get("map", 0)
        return [h2("1. The map: do graphs of the same phase sit together?"),
                html.P("Each dot is the graph of one setting in one kind of phase, described by all metrics. Dots close together are alike. Every panel is the same map with one kind in colour; bigger dots are bigger models."),
                chart(small_maps(pd.read_parquet(files[1]), colors, tasks, font)),
                soft(f"Two axes cannot show every distance: these show {share:.0%} of the variation. Use the grids below for exact comparisons."),
                h2("2. The numbers: within and across phases"),
                html.P("Different tasks of the same model size are compared, because size changes the graph most. Redder is more alike."),
                chart(grids(pd.read_parquet(files[0]), font)),
                soft("Top: mean Wasserstein distance. The outlined diagonal is the same kind of phase in different tasks. 1 is one standard deviation of a metric over all settings and phases. "
                     "Bottom: how much further apart two kinds are than graphs of the same kind; 0 means they cannot be told apart. "
                     "Hover for the 95% interval (whole sizes resampled) and for the control: the same number when each task is given the phases of another task of the same model.")]

    layout = html.Div([html.H1("How similar are graphs within a phase, and across phases?", style=dict(fontSize=32, margin="20px 0 8px")), html.Div(id="b-content")])
    return layout, lambda app: app.callback(Output("b-content", "children"), Input("tab", "value"))(content)
