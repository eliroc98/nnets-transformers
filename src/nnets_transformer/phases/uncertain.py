"""Page 2: the cuts that do not return reliably, each with the fit without it and its position in every refit."""
import json
from pathlib import Path

import plotly.graph_objects as go
from dash import dcc, html
from plotly.subplots import make_subplots

from .rule import describe, landings

WITH, WITHOUT, INK, COLUMNS, FIRM = "#d9480f", "#1d2bd8", "#14110f", 3, .8


def label(step):
    return f"{step / 1000:g}k" if step >= 1000 else str(step)


def weak(path):
    """([cuts whose bend is nearly always there but moves], [cuts that may not exist]), least supported first."""
    moving, doubtful = [], []
    for s in json.loads(Path(path).read_text()):
        for i, cut in enumerate(s["cuts"]):
            if cut["returns"] < FIRM:
                (moving if cut["returns"] + cut["moves"] >= FIRM else doubtful).append((s, i, cut))
    order = lambda item: item[2]["returns"]
    return sorted(moving, key=order), sorted(doubtful, key=order)


def panels(items, frames, tasks, font):
    rows = -(-len(items) // COLUMNS)
    titles = [f"<b>{tasks.get(s['task'], s['task'])}, {s['model'][7:]}</b>, cut at {label(c['step'])}<br>returns {c['returns']:.0%}, "
              f"moves {c['moves']:.0%}, vanishes {c['vanishes']:.0%}" for s, _, c in items]
    height = 90 + 235 * rows
    figure = make_subplots(rows, COLUMNS, subplot_titles=titles, vertical_spacing=85 / height, horizontal_spacing=.06)
    for n, (s, i, cut) in enumerate(items):
        frame, at = frames[s["task"], s["model"]], [c["at"] for c in s["cuts"]]
        steps, y = frame.step.tolist(), frame.score.to_numpy()
        a, b = at[i - 1] if i else 0, at[i + 1] if i + 1 < len(at) else len(y) - 1
        x, place = list(range(a, b + 1)), dict(row=n // COLUMNS + 1, col=n % COLUMNS + 1)
        low, high = y[a:b + 1].min(), y[a:b + 1].max()
        ground = low - .1 * (high - low)
        found = landings(at, i, s["refits"])
        figure.add_scatter(x=x, y=y[a:b + 1], line=dict(color=INK, width=1), opacity=.55, customdata=steps[a:b + 1],
                           hovertemplate="step %{customdata:,}<br>%{y:.3f}<extra></extra>", **place)
        for bends, tone in ((at[:i] + at[i + 1:], WITHOUT), (at, WITH)):
            figure.add_scatter(x=x, y=describe(y, bends)[1][a:b + 1], line=dict(color=tone, width=2.5), hoverinfo="skip", mode="lines", **place)
        figure.add_scatter(x=found, y=[ground] * len(found), mode="markers", hoverinfo="skip",
                           marker=dict(symbol="line-ns", size=11, line=dict(color=WITH, width=2)), opacity=.35, **place)
        figure.add_vline(x=cut["at"], line=dict(color=INK, width=1, dash="dot"), **place)
        ticks = [k for k in (a, cut["at"], b) if k == cut["at"] or abs(k - cut["at"]) > .12 * (b - a)]
        figure.update_xaxes(tickvals=ticks, ticktext=[label(steps[k]) for k in ticks], range=[a - .02 * (b - a), b + .02 * (b - a)], **place)
    figure.update_yaxes(gridcolor="#eceef3", zeroline=False, nticks=4)
    figure.update_annotations(font_size=12)
    figure.update_layout(height=height, margin=dict(l=50, r=20, t=60, b=30), font=dict(font, size=11), plot_bgcolor="white", showlegend=False)
    return figure


def content(path, settings, tasks, font):
    if not Path(path).exists():
        return html.P(f"No results yet: {path} is missing. Run the feasibility command first.")
    frames = {(s["task"], s["model"]): s["frame"] for s in settings}
    moving, doubtful = weak(path)
    total = sum(len(s["cuts"]) for s in json.loads(Path(path).read_text()))
    key = lambda text, tone: html.Span([html.I(style=dict(background=tone, display="inline-block", width=22, height=3, marginRight=6,
                                                          verticalAlign="middle")), text], style=dict(marginRight=18))
    graph = lambda items: dcc.Graph(figure=panels(items, frames, tasks, font), config=dict(displayModeBar=False)) if items else html.P("None.")
    return html.Div([
        html.H1("Which cuts are uncertain?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P(f"{len(moving) + len(doubtful)} of {total} cuts return in less than 80% of refits on a random 90% of the checkpoints. "
               "Each panel runs from the previous cut to the next one."),
        html.Div([key("score", INK), key("fit with the cut", WITH), key("fit without it", WITHOUT), key("small marks: where each refit put the cut", WITH)]),
        html.H2(f"The bend is there, but its position moves ({len(moving)})", style=dict(fontSize=22)),
        html.P("At least 80% of refits put a bend somewhere in this stretch. Kept as a transition zone, from the 5th to the 95th "
               "percentile of the marks."), graph(moving),
        html.H2(f"The bend may not exist ({len(doubtful)})", style=dict(fontSize=22)),
        html.P("More than 20% of refits need no bend in this stretch. The two phases are merged."), graph(doubtful)])
