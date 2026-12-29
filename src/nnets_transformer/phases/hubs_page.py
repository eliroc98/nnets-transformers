"""Page "Do the same components stay hubs?": overlap of the hubs between every two checkpoints, identity kept between phases, and
since when the final hubs are hubs. Reads hub_overlap.npz, hub_between.parquet and hub_final.parquet of the chosen networks."""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from .networks import place, stamp

ROLES = {"out_strength": "Sending", "closeness_out": "Sending", "betweenness": "In between", "in_strength": "Receiving", "closeness_in": "Receiving",
         "pagerank": "Receiving"}
NAMES = {"Sending": "Sending hubs (out-strength, out-closeness)", "In between": "Hubs in between (betweenness)",
         "Receiving": "Receiving hubs (in-strength, in-closeness, PageRank)"}
LINES = {"Sending": "#2a78d6", "In between": "#8d8a84", "Receiving": "#c2410c"}
STEPS = [("Start", "Fast rise"), ("Fast rise", "Slow rise"), ("Slow rise", "Plateau"), ("Fast rise", "Plateau")]
ALIKE = [[0, "#fdf8f4"], [.25, "#f6cdb8"], [.5, "#e07a5f"], [.75, "#a8262b"], [1, "#4a0713"]]  # red: more alike; purple is kept for differences
GREY, INK = "#8d8a84", "#14110f"
TOGETHER = {"none": "No aggregation: one size, one task", "sizes": "All sizes together, one task", "tasks": "All tasks together, one size",
            "both": "All sizes and tasks together"}
MEANING = [("Out-strength", "Speaker", "Changing it changes other components strongly in total."),
           ("Out-closeness", "Spreader", "A change in it reaches much of the network through few, strong steps."),
           ("Betweenness", "Relay", "Many of the strongest routes between other components pass through it."),
           ("In-strength", "Listener", "It responds strongly in total when other components change."),
           ("In-closeness", "Collector", "Changes anywhere in much of the network reach it through few, strong steps."),
           ("PageRank", "Sink", "Influence accumulates in it, in particular from components that are themselves strongly influenced.")]
FILES = ("hub_overlap.npz", "hub_between.parquet", "hub_final.parquet")


@lru_cache(maxsize=4)
def _overlap(key):
    with np.load(key[0]) as z:
        return {k: z[k] for k in z.files}


@lru_cache(maxsize=16)
def _table(key):
    return pd.read_parquet(key[0])


def selected(settings, over, task, model):
    """The (task, model) pairs shown."""
    return [k for k in settings if (over in ("sizes", "both") or k[1] == model) and (over in ("tasks", "both") or k[0] == task)]


def overlap(data, keys, role):
    """Checkpoints that all settings have, and the average overlap between every two of them."""
    steps = sorted(set.intersection(*(set(data[f"{t}|{m}|steps"].tolist()) for t, m in keys)))
    parts = []
    for t, m in keys:
        at = np.searchsorted(data[f"{t}|{m}|steps"], steps)
        parts.append(data[f"{t}|{m}|{role}"][np.ix_(at, at)].astype(float))
    parts = np.array(parts)
    count = np.isfinite(parts).sum(0)
    return steps, np.where(count > 0, np.nansum(parts, 0) / np.maximum(count, 1), np.nan)


def kept(table):
    """Share of the identity kept beyond the types: averages over the settings of a model, then over models."""
    if table.empty:
        return np.nan
    m = table.groupby(["model", "task"])[["between", "inside", "chance"]].mean().groupby("model").mean().mean()
    return (m["between"] - m["chance"]) / (m["inside"] - m["chance"])


def of(table, keys):
    return table[pd.MultiIndex.from_frame(table[["task", "model"]]).isin(keys)]


def matrices(data, kinds, keys, colors, position, font):
    figure = make_subplots(1, 3, subplot_titles=list(NAMES.values()), horizontal_spacing=.05)
    ticks = [0, 8, 128, 1000, 10000, 143000]
    for c, role in enumerate(NAMES, 1):
        steps, z = overlap(data, keys, role)
        x = [position(s) for s in steps]
        edge = np.r_[x[0], (np.array(x[1:]) + x[:-1]) / 2, x[-1]]
        rows = of(kinds, keys)
        most = rows[rows.step.isin(steps)].groupby("step").kind.agg(lambda v: v.mode()[0]).reindex(steps)
        named = np.array([f"{s:,}" for s in steps])
        figure.add_heatmap(z=z, x=edge, y=edge, zmin=0, zmax=1, colorscale=ALIKE, showscale=c == 3, colorbar=dict(title="overlap", thickness=12),
                           customdata=np.dstack(np.meshgrid(named, named)), hovertemplate="steps %{customdata[1]} and %{customdata[0]}<br>overlap %{z:.2f}<extra></extra>", row=1, col=c)
        start = 0
        for i in range(1, len(steps) + 1):  # one rectangle per stretch of the same phase, below and left of the matrix
            if i == len(steps) or most.iloc[i] != most.iloc[start]:
                for box in (dict(x0=edge[start], x1=edge[i], y0=-1.1, y1=-.3), dict(y0=edge[start], y1=edge[i], x0=-1.1, x1=-.3)):
                    figure.add_shape(type="rect", line_width=0, fillcolor=colors.get(most.iloc[start], GREY), row=1, col=c, **box)
                start = i
        axis = dict(tickvals=[position(t) for t in ticks], ticktext=[f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks], showgrid=False, zeroline=False, range=[-1.2, edge[-1]])
        figure.update_xaxes(title="training step", constrain="domain", **axis, row=1, col=c)
        figure.update_yaxes(scaleanchor=f"x{c if c > 1 else ''}", constrain="domain", **axis, row=1, col=c)
    figure.update_annotations(font_size=13)
    figure.update_layout(height=500, font=font, plot_bgcolor="white", margin=dict(l=50, r=10, t=50, b=50))
    return figure


def identity(table, keys, font):
    figure, rows = go.Figure(), of(table, keys)
    rows = rows[rows.j == rows.i + 1].assign(role=rows.metric.map(ROLES)).dropna(subset=["between", "inside", "chance"])
    x = [f"{a} → {b}" for a, b in STEPS]
    for role in NAMES:
        for own in (True, False):
            part = rows[(rows.role == role) & (rows.own == own)]
            cells = [part[(part.a == a) & (part.b == b)] for a, b in STEPS]
            y = [kept(q) for q in cells]
            figure.add_bar(x=x, y=y, name=role + ("" if own else ", phases of another task"), marker_color=LINES[role], opacity=1 if own else .35,
                           text=["" if np.isnan(v) else f"{v:.2f}" for v in y], textposition="outside", customdata=[len(q[["task", "model", "i"]].drop_duplicates()) for q in cells],
                           hovertemplate="%{x}<br>identity kept %{y:.2f}<br>%{customdata} cases<extra>" + role + "</extra>")
    figure.add_hline(y=1, line=dict(color=GREY, dash="dot"))
    figure.update_layout(height=400, barmode="group", font=font, plot_bgcolor="white", margin=dict(l=60, r=10, t=20, b=40), legend=dict(orientation="h", y=-.15),
                         yaxis=dict(title="share of identity kept", gridcolor="#eceef3", zerolinecolor=GREY))
    return figure


def traced(table, keys, position, font):
    figure, rows = go.Figure(), of(table, keys)
    rows = rows.assign(role=rows.metric.map(ROLES)).dropna(subset=["found"])
    common = rows.groupby("step")[["task", "model"]].apply(lambda q: len(q.drop_duplicates()))
    rows = rows[rows.step.isin(common[common == common.max()].index)]
    for role in NAMES:
        m = rows[rows.role == role].groupby("step")[["found", "chance"]].mean()
        for what, dash in (("found", "solid"), ("chance", "dot")):
            figure.add_scatter(x=[position(s) for s in m.index], y=m[what], mode="lines", line=dict(color=LINES[role], dash=dash, width=2.5 if what == "found" else 1.5),
                               name=role + ("" if what == "found" else ", expected from their types"), customdata=[f"{s:,}" for s in m.index],
                               hovertemplate="step %{customdata}<br>%{y:.0%}<extra>" + role + "</extra>")
    ticks = [0, 8, 128, 1000, 3000, 10000, 30000, 143000]
    figure.update_xaxes(tickvals=[position(t) for t in ticks], ticktext=[f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks], gridcolor="#eceef3", title="training step")
    figure.update_yaxes(range=[0, 1], tickformat=".0%", gridcolor="#eceef3", title="final hubs that are already hubs")
    figure.update_layout(height=400, font=font, plot_bgcolor="white", margin=dict(l=60, r=10, t=20, b=40), legend=dict(orientation="h", y=-.2))
    return figure


def build(folder, tasks, colors, position, font, models=()):
    folder, models = place(folder), list(models)
    grey = dict(color="#5c5f6b", maxWidth="100ch")
    page = html.Div([
        html.H1("Do the same components stay hubs?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P("Hubs are the most central components of a checkpoint, down to the elbow of the ranking. Sending hubs change many others when we intervene on them, "
               "receiving hubs respond to many interventions, and hubs in between lie on many shortest paths.", style=grey),
        html.Details([html.Summary("What does a hub of each centrality do?", style=dict(cursor="pointer", fontWeight=600)),
                      html.Table([html.Tr([html.Td(html.B(a)), html.Td(b), html.Td(c)], style=dict(borderBottom="1px solid #eceef3")) for a, b, c in MEANING],
                                 style=dict(borderSpacing="14px 4px", margin="8px 0")),
                      html.P("Strong edges count as short, so a short path is a chain of strong influences. These are positions in the network of influences: they do not show "
                             "which information a component carries, or that a task needs it.", style=grey)], style=dict(margin="0 0 16px")),
        html.Div([html.B("Aggregation"), dcc.RadioItems([dict(label=v, value=k) for k, v in TOGETHER.items()], "none", id="h-over", inline=True,
                                                        labelStyle=dict(marginRight=22), inputStyle=dict(marginRight=6), persistence=True)]),
        html.Div([html.Label(["Model size", dcc.Dropdown(models, "pythia-1b" if "pythia-1b" in models else next(iter(models), None), id="h-model", clearable=False, style=dict(width=180))], id="h-model-box"),
                  html.Label(["Task", dcc.Dropdown([dict(label=v, value=k) for k, v in tasks.items()], "ioi", id="h-task", clearable=False, style=dict(width=220))], id="h-task-box")],
                 style=dict(display="flex", gap=16, margin="10px 0")),
        html.Div(id="h-content")])

    def register(app):
        @app.callback(Output("h-model-box", "style"), Output("h-task-box", "style"), Input("h-over", "value"))
        def _menus(over):
            return tuple(dict(display="block" if on else "none") for on in (over in ("none", "tasks"), over in ("none", "sizes")))

        @app.callback(Output("h-content", "children"), Input("h-over", "value"), Input("h-model", "value"), Input("h-task", "value"))
        def _content(over, model, task):
            if not all((folder / f).exists() for f in FILES):
                return html.P("The hub results of these networks have not been computed yet.")
            data, between, final = _overlap(stamp(folder / FILES[0])), _table(stamp(folder / FILES[1])), _table(stamp(folder / FILES[2]))
            keys = selected([tuple(k.split("|")[:2]) for k in data if k.endswith("|steps")], over, task, model)
            if not keys:
                return html.P("There are no networks for this selection.")
            kinds = final[["task", "model", "step", "kind"]].drop_duplicates()
            head = lambda t: html.H2(t, style=dict(fontSize=22, marginTop=30))
            graph = lambda f: dcc.Graph(figure=f, config=dict(displayModeBar=False))
            return [html.P(f"{len(keys)} setting{'s' * (len(keys) > 1)} shown.", style=grey),
                    head("1. How similar are the hubs of any two checkpoints?"),
                    html.P("Jaccard overlap: components that are hubs at both steps, out of those that are hubs at either. Darker red is more alike. The strips show the phases. "
                           "Dark blocks are periods with stable hubs, and white bands are checkpoints without hubs because all components are equally central. A high value can come from the types alone, which section 2 corrects for.", style=grey),
                    graph(matrices(data, kinds, keys, colors, position, font)),
                    head("2. How much identity is kept from one phase to the next?"),
                    html.P("1: hubs change no more between the two phases than inside them. 0: only the types of the hubs stay, not the components. "
                           "Pale bars use the phases of another task of the same model; if they are as high, the phases of the task itself are not special. "
                           "With a single setting, a step may be missing and values are rough.", style=grey),
                    graph(identity(between, keys, font)),
                    head("3. Since when are the final hubs hubs?"),
                    html.P("Final hubs are hubs in at least half of the last 20 checkpoints. Dotted lines show what their types alone would predict: only the distance above them is about the components themselves.", style=grey),
                    graph(traced(final, keys, position, font))]
    return page, register
