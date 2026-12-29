"""Pages 3 and 4: the distribution of every graph metric in every phase, and how alike they are between settings."""
from functools import lru_cache
import json
from pathlib import Path

from dash import Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .graph import GROUPS, KINDS, UNCLEAR, block

COLORS = dict(zip(KINDS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])) | {UNCLEAR: "#6b6f7d"}
SCALE = [[0, "#c4161c"], [.5, "#f3f3f3"], [1, "#2370cd"]]  # small distances are red
INK, SOFT, ZONE, LEFT, ROW = "#14110f", "#5c5f6b", "#d5d7de", 200, 92
WHO = dict(betweenness="Betweenness", closeness_in="Closeness-in", closeness_out="Closeness-out", in_strength="In-strength",
           out_strength="Out-strength", pagerank="PageRank")
PART = {"attn.k": "keys", "attn.q": "queries", "attn.v": "values", "attn.z": "head outputs", "attn.rot_k": "rotary keys",
        "attn.rot_q": "rotary queries", "hook_embed": "embedding", "mlp.post": "MLP"}
MISSING = "No results yet. Run the graph command first."


def section(name):
    """Heading under which a metric is drawn."""
    return f"Hub composition: {WHO[name[10:].split('/')[0]]} hubs" if name.startswith("hub comp: ") else block(name)


def label(name):
    if name.startswith("hub churn: "):
        return WHO[name[11:]] + " hubs"
    if name.startswith("hub comp: "):
        return "Share of " + PART.get(name.split("/")[1], name.split("/")[1])
    if " (" in name:
        who, how = name[:-1].split(" (")
        return f"{WHO[who]}, {how}"
    return dict(active_nodes="Active nodes", num_edges="Number of edges").get(name, name)


def number(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def density(x, grid):
    """Gaussian density with its highest point at 1; the bandwidth has a floor so that a constant metric is a thin spike."""
    iqr = np.subtract(*np.quantile(x, [.75, .25])) / 1.34
    width = max(.9 * min(x.std(), iqr or x.std()) * len(x) ** -.2, .012)
    d = np.exp(-.5 * ((grid[:, None] - x) / width) ** 2).sum(1)
    return d / d.max()


def build(settings, folder, tasks, position, font):
    """(layout of page 3, layout of page 4, register callbacks)"""
    folder = Path(folder)
    order_task, order_size = (list(dict.fromkeys(s[k] for s in settings)) for k in ("task", "model"))
    title = lambda t: tasks.get(t, t)

    @lru_cache(2)
    def read(changed):
        series = {k: d.reset_index(drop=True) for k, d in pd.read_parquet(folder / "graph_series.parquet").groupby(["task", "model"])}
        return series, pd.read_parquet(folder / "graph_phases.parquet"), pd.read_parquet(folder / "graph_distances.parquet"), json.loads((folder / "graph_similarity.json").read_text())

    def saved():
        last = folder / "graph_similarity.json"  # written last
        return read(last.stat().st_mtime) if last.exists() else None

    def parts(table, task, model):
        d = table[(table.task == task) & (table.model == model)].drop_duplicates("phase").sort_values("phase")
        return list(d.itertuples())

    def values(d, r):
        return d.iloc[r.first:r.end + (r.end == len(d) - 1)]

    def columns(height, top):
        figure = make_subplots(1, len(order_task), horizontal_spacing=.012, shared_yaxes=True)
        figure.update_layout(height=height, showlegend=False, font=font, plot_bgcolor="white", margin=dict(l=LEFT, r=10, t=top, b=28))
        return figure

    def scores(model):
        series, table, _, _ = saved()
        figure = columns(200, 28)
        for c, task in enumerate(order_task, 1):
            d = series[task, model]
            found = parts(table, task, model)
            bands = [(r.first_step, r.end_step, COLORS[r.kind], .3, str(r.phase), f"phase {r.phase}, {r.kind.lower()}") for r in found]
            bands += [(p.end_step, q.first_step, ZONE, .8, "?", "transition, exact cut uncertain") for p, q in zip(found, found[1:]) if q.first > p.end]
            says = [next(w for a, b, *_, w in reversed(sorted(bands)) if a <= v <= b) for v in d.step]
            # the curve comes first: plotly leaves out rectangles of a panel that is still empty
            figure.add_scatter(x=[position(v) for v in d.step], y=d.score, line=dict(color=INK, width=1.5), customdata=list(zip(d.step, says)),
                               hovertemplate="step %{customdata[0]:,}<br>P(correct) %{y:.3f}<br>%{customdata[1]}<extra></extra>", row=1, col=c)
            for a, b, fill, strength, name, _ in bands:
                a, b = position(a), position(b)
                figure.add_vrect(x0=a, x1=b, fillcolor=fill, opacity=strength, line_width=0, layer="below", row=1, col=c)
                figure.add_annotation(x=(a + b) / 2, y=1.07, text=f"<b>{name}</b>", showarrow=False, row=1, col=c)
            for p, q in zip(found, found[1:]):
                for at in {p.end_step, q.first_step}:
                    figure.add_vline(x=position(at), line=dict(color=INK, width=1, dash="dash" if q.weak else "solid"), row=1, col=c)
            n = "" if c == 1 else str(c)
            figure.add_annotation(x=.5, xref=f"x{n} domain", y=1, yref="paper", yanchor="bottom", yshift=6, text=f"<b>{title(task)}</b>", showarrow=False)
        ticks = [0, 32, 1000, 10000, 100000]
        figure.update_xaxes(tickvals=[position(t) for t in ticks], ticktext=["0", "32", "1k", "10k", "100k"], range=[-.6, position(143000) + .6], showgrid=False, zeroline=False)
        figure.update_yaxes(range=[-.03, 1.16], tickvals=[0, .5, 1], gridcolor="#eceef3", zeroline=False)
        figure.update_yaxes(title="P(correct)", col=1)
        return figure

    def ridges(model, names):
        series, table, _, _ = saved()
        cell = {t: parts(table, t, model) for t in order_task}
        most, grid = max(len(v) for v in cell.values()), np.linspace(0, 1, 90)
        step, scale = .8 / most, {}
        for n in names:
            x = [np.quantile(values(series[t, model][n], r), [.02, .98]) for t in order_task for r in cell[t]]
            low, high = min(v[0] for v in x), max(v[1] for v in x)
            scale[n] = (low, high if high > low else low + 1)
        figure, dots, arrows = columns(ROW * len(names) + 36, 8), [], []
        for c, task in enumerate(order_task, 1):
            d = series[task, model]
            for r in cell[task]:
                tone, px, py, mx, my, text, open_ = COLORS[r.kind], [], [], [], [], [], []
                for row, n in enumerate(names):
                    base, raw = -(row + .2 + step * r.phase - step * .15), values(d[n], r).to_numpy(float)
                    x = (raw - scale[n][0]) / (scale[n][1] - scale[n][0])
                    if len(x) < 5:
                        mx += list(np.clip(x, 0, 1)); my += [base] * len(x)
                        text += [f"{label(n)}, phase {r.phase} ({r.kind.lower()})<br>step {s:,}: {v:.4g}" for s, v in zip(values(d.step, r), raw)]
                        open_ += ["circle-open"] * len(x)
                        continue
                    y = density(x, grid)
                    keep = np.flatnonzero(y > .004)
                    if len(keep):
                        g, h = grid[keep[0]:keep[-1] + 1], y[keep[0]:keep[-1] + 1]
                        px += [g[0], *g, g[-1], g[0], None]
                        py += [base, *(base + h * step * 1.45), base, base, None]
                    q = np.quantile(raw, [.05, .5, .95])
                    mx.append(float(np.clip(np.median(x), 0, 1))); my.append(base); open_.append("circle")
                    text.append(f"{label(n)}, phase {r.phase} ({r.kind.lower()})<br>steps {r.first_step:,} to {r.end_step:,}, {len(x)} checkpoints"
                                f"<br>median {q[1]:.4g}, 90% of values {q[0]:.4g} to {q[2]:.4g}")
                figure.add_scatter(x=px, y=py, fill="toself", mode="lines", line=dict(color="white", width=1), fillcolor=tone, opacity=.85,
                                   hoverinfo="skip", row=1, col=c)
                dots.append((c, go.Scatter(x=mx, y=my, mode="markers", text=text, hovertemplate="%{text}<extra></extra>", marker=dict(
                    color=tone, size=7, symbol=open_, line=dict(color=[tone if v == "circle-open" else "white" for v in open_], width=[2 if v == "circle-open" else 1 for v in open_])))))
        for c, task in enumerate(order_task, 1):  # how far each distribution is from that of the phase before
            d = table[(table.task == task) & (table.model == model) & table.metric.isin(names)].sort_values("phase")
            for n, q in d.groupby("metric"):
                q, row = list(q.itertuples()), names.index(n)
                for before, now in zip(q, q[1:]):
                    way = np.sign(now.median - before.median) if now.moved >= .005 else 0
                    arrows.append((c, now.moved, -(row + .2 + step * (now.phase - .5) - step * .15), {1: "triangle-up", -1: "triangle-down"}.get(way, "circle"),
                                   f"{label(n)}, phase {before.phase} to {now.phase} ({before.kind.lower()} to {now.kind.lower()})<br>distance {now.moved:.2f}"
                                   f"<br>median {before.median:.4g} to {now.median:.4g}"))
        for c in range(1, len(order_task) + 1):
            _, far, y, symbol, text = zip(*(a for a in arrows if a[0] == c)) if any(a[0] == c for a in arrows) else [()] * 5
            figure.add_scatter(x=[1.1] * len(far), y=y, mode="markers+text", text=[f"{v:.1f}" for v in far], textposition="middle right",
                               textfont=dict(size=10, color=SOFT), hovertext=text, hovertemplate="%{hovertext}<extra></extra>",
                               marker=dict(symbol=symbol, size=9, color=far, cmin=0, cmax=3, colorscale=[[0, "#dfe1e8"], [1, INK]]), row=1, col=c)
        for c, trace in dots:  # above every ridge
            figure.add_trace(trace, row=1, col=c)
        for row, n in enumerate(names):
            low, high = scale[n]
            figure.add_annotation(x=0, xref="paper", xanchor="right", xshift=-12, y=-(row + .5), yref="y", align="right", showarrow=False,
                                  text=f"{label(n)}<br><span style='font-size:11px;color:{SOFT}'>{number(low)} to {number(high)}</span>")
            if row:
                figure.add_hline(y=-row - .02, line=dict(color="#dfe1e8", width=1))
        figure.update_xaxes(range=[-.03, 1.3], showticklabels=False, showgrid=False, zeroline=False, showline=False)
        figure.update_yaxes(range=[-len(names), 0], showticklabels=False, showgrid=False, zeroline=False)
        return figure

    chart = lambda f, **k: dcc.Graph(figure=f, config=dict(displayModeBar=False), **k)
    key = lambda k: html.Span([html.I(style=dict(background=COLORS.get(k, ZONE), display="inline-block", width=22, height=12, marginRight=6)), k], style=dict(marginRight=16))

    def ridge_page(model):
        if not saved():
            return MISSING
        metrics = [n for n in next(iter(saved()[0].values())).columns if n not in ("step", "score", "task", "model")]
        groups = {}
        for n in sorted(metrics, key=lambda n: GROUPS.index(block(n))):
            groups.setdefault(section(n), []).append(n)
        return [html.Div(chart(scores(model)), style=dict(position="sticky", top=0, zIndex=5, background="white", borderBottom="1px solid #dfe1e8")),
                *(html.Section([html.H2(name, style=dict(fontSize=20, margin="26px 0 4px")), chart(ridges(model, names))]) for name, names in groups.items())]

    def similarity(group, order):
        if not saved():
            return MISSING
        _, _, table, summary = saved()
        rows, usual = {k: v for k, v in summary[group].items() if k in KINDS}, summary[group]["any two"]
        cells = lambda tag, items: html.Tr([tag(v, style=dict(textAlign="left", padding="4px 22px 4px 0")) for v in items])
        chance = lambda p: "p < 0.001" if p < .001 else f"p = {p:.3f}"
        found = html.Table([cells(html.Th, ["Mean distance", "Settings", "Same size", "Same task", "Neither"]), *(
            cells(html.Td, [k, v["settings"], f"{v['same_size']:.2f} ({chance(v['p_size'])})", f"{v['same_task']:.2f} ({chance(v['p_task'])})",
                            f"{v['neither']:.2f}"]) for k, v in rows.items())], style=dict(margin="10px 0"))
        outer, inner = ("model", "task") if order == "model" else ("task", "model")
        rank = dict(model=order_size.index, task=order_task.index)
        name = dict(model=lambda v: v[7:], task=title)
        maps = []
        for k in rows:
            d = table[(table.kind == k) & (table.group == group)]
            info = d.drop_duplicates("a").set_index("a")
            at = sorted(info.index, key=lambda i: tuple(rank[w](info[f"{w}_a"][i]) for w in (outer, inner)))
            who = [dict(task=info.task_a[i], model=info.model_a[i]) for i in at]
            text = [f"{title(info.task_a[i])}, {info.model_a[i][7:]}: steps {info.steps_a[i]}, {info.checkpoints_a[i]} checkpoints" for i in at]
            z, n = d.pivot(index="a", columns="b", values="distance").loc[at, at].to_numpy(copy=True), len(at)
            np.fill_diagonal(z, np.nan)
            figure = go.Figure(go.Heatmap(z=z, x=list(range(n)), y=list(range(n)), zmin=0, zmax=2 * usual, colorscale=SCALE, hoverongaps=False,
                                          customdata=[[f"{a}<br>{b}" for b in text] for a in text], showscale=False,
                                          hovertemplate="%{customdata}<br><b>distance %{z:.2f}</b><extra></extra>"))
            starts = [i for i in range(n) if not i or who[i][outer] != who[i - 1][outer]]
            for i in starts[1:]:
                figure.add_vline(x=i - .5, line=dict(color=INK, width=1)); figure.add_hline(y=i - .5, line=dict(color=INK, width=1))
            middle = [(a + b - 1) / 2 for a, b in zip(starts, [*starts[1:], n])]
            names = [name[outer](who[i][outer]) for i in starts]
            figure.update_xaxes(tickvals=middle, ticktext=names, tickangle=-45, showgrid=False, zeroline=False)
            figure.update_yaxes(tickvals=middle, ticktext=names, autorange="reversed", showgrid=False, zeroline=False)
            figure.update_layout(height=620, font=font, plot_bgcolor="white", margin=dict(l=125, r=10, t=44, b=100),
                                 title=dict(text=f"<b>{k}</b>, {n} settings", x=0, xref="paper", font=dict(size=16)))
            maps.append(chart(figure))
        bar = html.Div(["0, identical", html.I(style=dict(background="linear-gradient(90deg, " + ", ".join(c for _, c in SCALE) + ")", display="inline-block",
                                                       width=220, height=12, margin="0 10px")), f"{2 * usual:.1f} or more; white is {usual:.2f}, any two phases"], style=dict(margin="14px 0"))
        return [found, bar, html.Div(maps, style=dict(display="grid", gridTemplateColumns="repeat(auto-fit, minmax(560px, 1fr))", gap=16))]

    heading = lambda text: html.H1(text, style=dict(fontSize=32, margin="20px 0 8px"))
    line = dict(display="flex", gap=24, flexWrap="wrap", alignItems="center", margin="12px 0")
    ridge_layout = html.Div([
        heading("What does the graph look like in each phase?"),
        html.P("One column per task, one row per metric. Each ridge is the distribution of the metric over the checkpoints of one phase; "
               "phases come from P(correct) alone and are numbered in order. The colour says what the score does in them."),
        html.Div([dcc.Dropdown(order_size, "pythia-1b", id="g-model", clearable=False, style=dict(width=180)),
                  html.Div([key(k) for k in [*KINDS, "Transition"]])], style=line),
        html.P("Start: the beginning, while the score has hardly changed. Fast rise: more than 3.3% of the setting's whole score range per checkpoint. After it: slow rise, plateau or fall. Transition (?): the pace changes here but the exact step is uncertain, so these checkpoints are in no ridge. A solid line is a cut that passed the robustness checks, a dashed one did not pass all of them.", style=dict(color=SOFT)),
        html.P("The five tasks share one scale per metric, shown under its name; it covers the middle 96% of each phase. Every ridge has the same height. "
               "Left is low, right is high, and a filled dot marks the median. Phases with fewer than 5 checkpoints show one open circle per checkpoint and no ridge. "
               "Arrows on the right: how far the distribution moved from the phase before (Wasserstein distance), up or down; darker is further. 1 is one standard deviation of that metric over all settings and phases. Turnover before step 1,000 is not comparable with later, because those checkpoints are much closer together.",
               style=dict(color=SOFT)), html.Div(id="g-ridges")])
    similar_layout = html.Div([
        heading("Is the same kind of phase alike across sizes and tasks?"),
        html.P("Each cell compares two settings in the same kind of phase, by how far apart the distributions of their metrics are. Red: close. "
               "White: as far apart as any two phases picked at random. Blue: further."),
        html.Div([dcc.RadioItems({g: " " + g for g in GROUPS}, GROUPS[0], id="g-group", inline=True, labelStyle=dict(marginRight=16)),
                  dcc.RadioItems({"model": " order by size", "task": " order by task"}, "model", id="g-order", inline=True,
                                 labelStyle=dict(marginRight=16))], style=line),
        html.Div(id="g-similarity"),
        html.P("Distance is the Wasserstein distance: how far the values of one distribution must move to turn it into the other. Each metric is divided by "
               "its standard deviation over all settings and kinds of phase, then averaged. Short phases look further apart, because few checkpoints describe a distribution poorly. If a "
               "setting has two phases of one kind, their checkpoints are put together. Hover a cell to see the steps.", style=dict(color=SOFT))])

    def register(app):
        app.callback(Output("g-ridges", "children"), Input("g-model", "value"))(ridge_page)
        app.callback(Output("g-similarity", "children"), Input("g-group", "value"), Input("g-order", "value"))(similarity)
    return ridge_layout, similar_layout, register
