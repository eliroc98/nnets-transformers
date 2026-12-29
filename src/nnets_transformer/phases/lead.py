"""Does the graph change before the score? How far both have moved from their start to their end, at every checkpoint."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

FIRST, LAST = 5, 20  # checkpoints averaged into the start (steps 0 to 8) and the end
GRAPH, SCORE = "#3f2391", "#c4600c"
INK, SOFT = "#14110f", "#5c5f6b"
SHAPES = ["circle", "square", "diamond", "triangle-up", "x"]
ORIGIN = .5  # step 0 on a logarithmic axis
KEYS = ["task", "model"]


def moved(values):
    """Position of every row on the straight line from the start (0) to the end (1); nan if both are the same."""
    v = np.asarray(values, float).reshape(len(values), -1)
    a, b = v[:FIRST].mean(0), v[-LAST:].mean(0)
    length = float((b - a) @ (b - a))
    return (v - a) @ (b - a) / length if length > 1e-18 else np.full(len(v), np.nan)


def halfway(progress, steps):
    """First step from which the median of 3 neighbouring checkpoints is at least half of the way."""
    smooth = pd.Series(progress).rolling(3, center=True, min_periods=2).median().to_numpy()
    reached = np.flatnonzero(smooth >= .5 - 1e-9)
    return float(np.asarray(steps)[reached[0]]) if len(reached) else np.nan


def progress(series):
    """One row per checkpoint: `graph` and `way` (score). Metrics count equally, in units of their variation over all settings."""
    names = [c for c in series if c not in ("step", "score", *KEYS) and series[c].std() > 1e-12]
    z = (series[names] - series[names].mean()) / series[names].std()
    out = []
    for _, d in series.groupby(KEYS, sort=False):
        out.append(d[[*KEYS, "step"]].assign(graph=moved(z.loc[d.index]), way=moved(d.score)))
    return pd.concat(out, ignore_index=True)


def halves(table, phases):
    """The settings with a fast rise: the step at which graph and score are halfway, and both positions when the fast rise begins."""
    rise = phases[phases.kind == "Fast rise"].drop_duplicates(KEYS).set_index(KEYS)
    rows = []
    for key, d in table.groupby(KEYS, sort=False):
        if key in rise.index:
            i = int(rise.loc[key, "first"])
            rows.append(dict(zip(KEYS, key), graph=halfway(d.graph, d.step), score=halfway(d.way, d.step), rise=float(d.step.iloc[i]), graph_at_rise=d.graph.iloc[i], score_at_rise=d.way.iloc[i]))
    return pd.DataFrame(rows, columns=[*KEYS, "graph", "score", "rise", "graph_at_rise", "score_at_rise"])


def axis(title):
    at = [ORIGIN, 1, 8, 64, 512, 2000, 10000, 143000]
    return dict(type="log", title=title, tickvals=at, ticktext=["0", "1", "8", "64", "512", "2k", "10k", "143k"], showgrid=True, gridcolor="#eceef3", zeroline=False)


def curves(table, phases, colors, font):
    """Median over the settings with the middle half as a band; the phases are shaded if there is only one setting."""
    figure, single = go.Figure(), table[KEYS].drop_duplicates().shape[0] == 1
    place = lambda v: np.maximum(np.asarray(v, float), ORIGIN)
    if single:
        d = phases.sort_values("phase")
        for r in d.itertuples():
            figure.add_shape(type="rect", xref="x", yref="paper", x0=float(place(r.first_step)), x1=float(place(r.end_step)), y0=0, y1=1, fillcolor=colors.get(r.kind, "#c3c6d0"), opacity=.18, line_width=0, layer="below")
            figure.add_annotation(x=float(np.log10(place(r.first_step) * place(r.end_step)) / 2), y=1, yref="paper", yanchor="bottom", text=r.kind, showarrow=False, font=dict(size=11, color=SOFT))
    for column, name, color in (("graph", "graph (all metrics)", GRAPH), ("way", "score, P(correct)", SCORE)):
        q = table.groupby("step")[column].quantile([.25, .5, .75]).unstack()
        x = place(q.index)
        if not single:
            figure.add_scatter(x=[*x, *x[::-1]], y=[*q[.75], *q[.25][::-1]], fill="toself", mode="lines", line_width=0, fillcolor=color, opacity=.18, hoverinfo="skip", showlegend=False)
        figure.add_scatter(x=x, y=q[.5], name=name, mode="lines", line=dict(color=color, width=2.5), text=[f"{int(s):,}" for s in q.index], hovertemplate="step %{text}: %{y:.0%}<extra>" + name + "</extra>")
    figure.add_hline(y=.5, line=dict(color="#c3c6d0", width=1, dash="dot"))
    figure.update_xaxes(**axis("training step (logarithmic)"))
    figure.update_yaxes(title="way from start to end", tickformat=".0%", range=[-.3, 1.4], gridcolor="#eceef3", zeroline=False)
    figure.update_layout(height=430, font=font, plot_bgcolor="white", margin=dict(l=60, r=10, t=30, b=50), legend=dict(orientation="h", x=0, y=-.2, yanchor="top"))
    return figure


def dots(table, chosen, tasks, sizes, font):
    """Halfway step of the graph against that of the score, one dot per setting; below the diagonal the graph is first."""
    figure = go.Figure()
    figure.add_scatter(x=[ORIGIN, 2e5], y=[ORIGIN, 2e5], mode="lines", line=dict(color="#9a9daa", width=1, dash="dash"), hoverinfo="skip", showlegend=False)
    lit = set(map(tuple, chosen[KEYS].to_numpy()))
    apart = np.random.default_rng(0).uniform(-.05, .05, (len(table), 2))  # few distinct steps: dots would hide each other
    table = table.assign(x=np.maximum(table.score, ORIGIN) * 10 ** apart[:, 0], y=np.maximum(table.graph, ORIGIN) * 10 ** apart[:, 1])
    for shape, (task, name) in zip(SHAPES, tasks.items()):
        d = table[table.task == task].dropna(subset=["graph", "score"])
        if len(d):
            rank = [list(sizes).index(m) for m in d.model]
            figure.add_scatter(x=d.x, y=d.y, name=name, mode="markers",
                               marker=dict(symbol=shape, size=[6 + 1.2 * r for r in rank], color=GRAPH, opacity=[.85 if k in lit else .15 for k in zip(d.task, d.model)], line=dict(color="white", width=1)),
                               text=[f"{name}, {r.model}<br>graph halfway at step {r.graph:,.0f}, score at {r.score:,.0f}<br>when the fast rise begins (step {r.rise:,.0f}): graph {r.graph_at_rise:.0%}, score {r.score_at_rise:.0%}" for r in d.itertuples()],
                               hovertemplate="%{text}<extra></extra>")
    figure.add_annotation(x=.98, y=.04, xref="paper", yref="paper", text="graph first", showarrow=False, xanchor="right", font=dict(color=SOFT))
    figure.add_annotation(x=.02, y=.96, xref="paper", yref="paper", text="score first", showarrow=False, xanchor="left", font=dict(color=SOFT))
    figure.update_xaxes(**axis("step at which the score is halfway"))
    figure.update_yaxes(**axis("step at which the graph is halfway"))
    for update in (figure.update_xaxes, figure.update_yaxes):
        update(range=[np.log10(8), np.log10(2e5)])
    figure.update_layout(height=430, font=font, plot_bgcolor="white", margin=dict(l=60, r=10, t=30, b=50), legend=dict(orientation="h", x=0, y=-.2, yanchor="top", itemsizing="constant"))
    return figure
