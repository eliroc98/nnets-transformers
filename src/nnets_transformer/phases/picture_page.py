"""Dashboard tab: one influence network drawn as arcs at every checkpoint, with its hubs coloured by role."""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from . import picture
from .networks import NAMES, place, stamp

REPLACEMENTS = {"global-mean": "mean/noising/global-valid-position-mean-v1", "zero": "zero/noising",
                "position-mean": "mean/noising/position-aligned-example-mean-v1", "resampled-donor": "donor/noising/resample"}
SAYS = {"Sending": "Sending hub (out-strength)", "In between": "Hub in between (betweenness)", "Receiving": "Receiving hub (in-strength)", "No hub": "Other component"}
INK, SOFT, SHADES = "#14110f", "#5c5f6b", 5


@lru_cache(maxsize=6)
def network(exports, task, model, name):
    replacement, threshold = name.rsplit("_", 1)
    return picture.load(exports, task, model, REPLACEMENTS[replacement], float(threshold))


@lru_cache(maxsize=8)
def _kinds(key):
    return pd.read_parquet(key[0], columns=["task", "model", "step", "kind"])


def drawing(net, t, font, only=None):
    """`only`: name of the component whose links stand out."""
    W, names, who, x = net["W"][t], net["names"], picture.role(net["hub"], t), picture.line(net["names"])
    figure, (a, b), chosen = go.Figure(), np.nonzero(W), names.index(only) if only in names else -1
    shade, own, paths = np.minimum((W[a, b] * SHADES).astype(int), SHADES - 1), (a == chosen) | (b == chosen), picture.arcs(x, a, b)
    for strong in (False, True):
        for k in range(SHADES):
            on = (own == strong) & (shade == k)
            if on.any():
                path = np.concatenate([paths[on], np.full((on.sum(), 1, 2), np.nan)], 1).reshape(-1, 2)
                figure.add_scatter(x=path[:, 0], y=path[:, 1], mode="lines", hoverinfo="skip", showlegend=False,
                                   line=dict(color=INK if strong else picture.LINK, width=.5 + .35 * k), opacity=.8 if strong else (.1 + .07 * k) * (1 if chosen < 0 else .3))
    sent, received = W.sum(1), W.sum(0)
    most = max((w.sum(0) + w.sum(1)).max() for w in net["W"]) or 1
    for role in ("No hub", "Receiving", "In between", "Sending"):
        i = np.flatnonzero(who == role)
        figure.add_scatter(x=x[i], y=0 * x[i], mode="markers", name=f"{SAYS[role]}: {len(i)}", cliponaxis=False,
                           marker=dict(opacity=1, size=6 + 26 * np.sqrt((sent + received)[i] / most), color=picture.COLORS[role], line=dict(color="white", width=1)),
                           customdata=[(names[j], picture.title(names[j]), sent[j], (W[j] > 0).sum(), received[j], (W[:, j] > 0).sum(), SAYS[role]) for j in i],
                           hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[6]}<br>sends %{customdata[2]:.2f} over %{customdata[3]} links<br>"
                                         "receives %{customdata[4]:.2f} over %{customdata[5]} links<extra></extra>")
    layers = range(max(picture.site(n)[0] for n in names) + 1)
    every = max(1, len(layers) // 12)
    figure.update_layout(height=640, font=font, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-.1, x=.5, xanchor="center", itemsizing="constant"),
                         xaxis=dict(range=[x.min() - 3, x.max() + 3], showgrid=False, zeroline=False, tickvals=[x.min(), *(l * picture.WIDE + 3 for l in layers if l % every == 0)],
                                    ticktext=["embedding", *(f"layer {l}" if l == 0 else str(l) for l in layers if l % every == 0)]),
                         yaxis=dict(visible=False, range=[-np.ptp(x) * .025, np.ptp(x) * .51]), uirevision="same")
    return figure


def flow(net, step, position, axis, font):
    """Total strength of the links over training: by sender above the line, by receiver below."""
    figure, x = go.Figure(), [position(s) for s in net["steps"]]
    for table, sign, colors, verb in zip(picture.river(net), (1, -1), (picture.SENDERS, picture.RECEIVERS), ("sent", "received")):
        for group, color in colors.items():
            figure.add_scatter(x=x, y=sign * table[group], stackgroup=verb, mode="lines", line=dict(color="white", width=.8), fillcolor=color, name=f"{group} ({verb})",
                               customdata=np.stack([net["steps"], table[group]], -1), hovertemplate="step %{customdata[0]:,}<br>%{customdata[1]:.1f} " + verb + "<extra>" + group + "</extra>")
    most = max(net["W"].sum((1, 2)).max(), 1e-9)
    figure.add_vline(x=position(step), line=dict(color=INK, width=1.5))
    for y, text in ((most, "who sends influence"), (-most, "who receives it")):
        figure.add_annotation(x=0, y=y, xanchor="left", text=text, showarrow=False, font=dict(size=14, color=INK))
    figure.update_layout(height=380, font=font, plot_bgcolor="white", margin=dict(l=60, r=20, t=20, b=40), xaxis=axis,
                         yaxis=dict(title="total influence", range=[-1.1 * most, 1.1 * most], showgrid=False, zeroline=True, zerolinecolor="white", zerolinewidth=3, showticklabels=False), legend=dict(traceorder="normal"))
    return figure


def timeline(frame, kinds, colors, step, position, axis, font):
    figure, x = go.Figure(), [position(s) for s in frame.step]
    figure.add_scatter(x=x, y=frame.score, line=dict(color=INK, width=1.5), customdata=frame.step, hovertemplate="step %{customdata:,}<br>P(correct) %{y:.3f}<extra></extra>")
    kind = kinds.set_index("step").kind.reindex(frame.step).to_numpy()
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or kind[i] != kind[start]:
            if isinstance(kind[start], str):
                figure.add_vrect(x0=x[start], x1=x[min(i, len(x) - 1)], fillcolor=colors.get(kind[start], SOFT), opacity=.2, line_width=0)
                if i - start > 2:
                    figure.add_annotation(x=(x[start] + x[min(i, len(x) - 1)]) / 2, y=1.02, yref="paper", yanchor="bottom", text=kind[start], showarrow=False, font=dict(size=11, color=SOFT))
            start = i
    here = frame[frame.step == step]
    figure.add_scatter(x=[position(step)] * len(here), y=here.score, mode="markers", marker=dict(size=12, color=INK, line=dict(color="white", width=2)), hoverinfo="skip")
    figure.update_layout(height=190, font=font, plot_bgcolor="white", showlegend=False, margin=dict(l=60, r=20, t=24, b=40), xaxis=axis, yaxis=dict(title="P(correct)", gridcolor="#eceef3"))
    return figure


def build(settings, exports, folder, tasks, colors, position, axis, font):
    folder, exports = place(folder), str(exports)
    frames = {(s["task"], s["model"]): s["frame"] for s in settings}
    models = list(dict.fromkeys(s["model"] for s in settings))
    grey = dict(color=SOFT, maxWidth="100ch")
    page = html.Div([
        html.H1("What does the network look like as the model learns?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P("Every component of the model stands on one line, from the embedding to the last layer. Each arc is an influence, always from left to right, and it is darker where it is stronger. "
               "Dots grow with the total strength of their links and are coloured if they are hubs. A hub of several kinds takes the first colour in the order sending, in between, receiving.", style=grey),
        html.P("Inside a layer, the order is query, rotary query, key, rotary key, value, head output, MLP.", style=grey),
        html.Div([html.Label(["Model size", dcc.Dropdown(models, "pythia-1b" if "pythia-1b" in models else next(iter(models), None), id="n-model", clearable=False, style=dict(width=180))]),
                  html.Label(["Task", dcc.Dropdown([dict(label=v, value=k) for k, v in tasks.items()], "ioi", id="n-task", clearable=False, style=dict(width=220))]),
                  html.Label(["Links of (or select a dot)", dcc.Dropdown([], None, id="n-only", placeholder="all components", style=dict(width=200))]),
                  html.Button("Play", id="n-play", style=dict(height=36, padding="0 22px", alignSelf="flex-end")),
                  html.B(id="n-title", style=dict(alignSelf="flex-end", fontSize=18))], style=dict(display="flex", gap=16, margin="10px 0")),
        dcc.Slider(0, 1, 1, value=0, id="n-at", marks=None, updatemode="mouseup"),
        dcc.Graph(id="n-time", config=dict(displayModeBar=False)),
        dcc.Graph(id="n-net", config=dict(displaylogo=False, toImageButtonOptions=dict(format="svg", filename="influence_network"))),
        html.H2("How the influence changes over training", style=dict(fontSize=22, marginTop=30)),
        dcc.Graph(id="n-river", config=dict(displayModeBar=False)),
        dcc.Interval(id="n-tick", interval=900, disabled=True)])

    def register(app, plain):
        @plain.callback(Output("n-at", "max"), Output("n-at", "value"), Input("n-task", "value"), Input("n-model", "value"))
        def _range(task, model):
            frame = frames.get((task, model))
            return (len(frame) - 1, len(frame) - 1) if frame is not None else (0, 0)

        @plain.callback(Output("n-tick", "disabled"), Output("n-play", "children"), Output("n-at", "value", allow_duplicate=True), Input("n-play", "n_clicks"),
                        State("n-tick", "disabled"), State("n-at", "value"), State("n-at", "max"), prevent_initial_call=True)
        def _play(_, stopped, at, last):
            return (False, "Pause", 0 if at >= last else no_update) if stopped else (True, "Play", no_update)

        @plain.callback(Output("n-at", "value", allow_duplicate=True), Output("n-tick", "disabled", allow_duplicate=True), Output("n-play", "children", allow_duplicate=True),
                        Input("n-tick", "n_intervals"), State("n-at", "value"), State("n-at", "max"), prevent_initial_call=True)
        def _next(_, at, last):
            return (at + 1, no_update, no_update) if at < last else (no_update, True, "Play")

        @plain.callback(Output("n-at", "value", allow_duplicate=True), Input("n-time", "clickData"), State("n-task", "value"), State("n-model", "value"), prevent_initial_call=True)
        def _jump(click, task, model):
            at = np.flatnonzero(frames[task, model].step == click["points"][0].get("customdata")) if click else []
            return int(at[0]) if len(at) else no_update

        @plain.callback(Output("n-only", "value"), Input("n-net", "clickData"), prevent_initial_call=True)
        def _pick(click):
            data = click["points"][0].get("customdata") if click else None
            return data[0] if data else no_update

        @app.callback(Output("n-only", "options"), Output("n-net", "figure"), Output("n-river", "figure"), Output("n-time", "figure"), Output("n-title", "children"), Input("n-task", "value"), Input("n-model", "value"),
                      Input("n-at", "value"), Input("n-only", "value"), Input("tab", "value"))
        def _draw(task, model, at, only, tab):
            if tab != "picture" or (task, model) not in frames:
                return (no_update,) * 5
            name = folder.name.get() if hasattr(folder, "name") else None
            net, frame = network(exports, task, model, name if name in NAMES else next(iter(NAMES))), frames[task, model]
            step = int(frame.step.iloc[min(at, len(frame) - 1)])
            if step not in net["steps"]:
                return no_update, go.Figure(), no_update, no_update, f"Step {step:,}: no network"
            t = net["steps"].index(step)
            kinds = _kinds(stamp(folder / "graph_checkpoints.parquet"))
            kinds = kinds[(kinds.task == task) & (kinds.model == model)].drop_duplicates("step")
            return [dict(label=picture.title(n), value=n) for n in net["names"]], drawing(net, t, font, only), flow(net, step, position, axis, font), timeline(frame, kinds, colors, step, position, axis, font), f"Step {step:,}, {(net['W'][t] > 0).sum():,} edges"
    return page, register
