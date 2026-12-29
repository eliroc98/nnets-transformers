"""Page 3: the graph in every phase, for one setting, for one metric in all sizes and tasks, and for all metrics."""
from functools import lru_cache
import json
from pathlib import Path

from dash import Input, Output, dcc, html, no_update
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .graph import block

SCALE = [[0, "#1d2bd8"], [.5, "#eceef3"], [1, "#d9480f"]]
SHADES = ["#b9bcc8", "#d9480f", "#f5b041", "#1d2bd8", "#0b7a75"]
WHO = dict(betweenness="Betweenness", closeness_in="Closeness-in", closeness_out="Closeness-out", in_strength="In-strength",
           out_strength="Out-strength", pagerank="PageRank")
PART = {"attn.k": "keys", "attn.q": "queries", "attn.v": "values", "attn.z": "head outputs", "attn.rot_k": "rotary keys",
        "attn.rot_q": "rotary queries", "hook_embed": "embedding", "mlp.post": "MLP"}
BLOCKS = ["Topology", "Hub turnover", "Hub composition"]
MISSING = "No results yet. Run the graph command first."


def label(name):
    if name.startswith("hub churn: "):
        return f"Turnover of {WHO[name[11:]].lower() if name[11:] != 'pagerank' else 'PageRank'} hubs"
    if name.startswith("hub comp: "):
        who, part = name[10:].split("/")
        return f"{WHO[who]} hubs: share of {PART.get(part, part)}"
    if " (" in name:
        who, how = name[:-1].split(" (")
        return f"{WHO[who]}, {how}"
    return dict(active_nodes="Active nodes", num_edges="Number of edges").get(name, name)


def build(settings, folder, tasks, position, axis, font):
    """(layout, register callbacks)"""
    folder = Path(folder)
    order_task, order_size = (list(dict.fromkeys(s[k] for s in settings)) for k in ("task", "model"))

    @lru_cache(4)
    def read(changed):
        series = {k: d.reset_index(drop=True) for k, d in pd.read_parquet(folder / "graph_series.parquet").groupby(["task", "model"])}
        phases = {k: d for k, d in pd.read_parquet(folder / "graph_phases.parquet").groupby(["task", "model"])}
        return series, phases, pd.read_parquet(folder / "graph_changes.parquet"), json.loads((folder / "graph_alike.json").read_text())

    def saved():
        last = folder / "graph_alike.json"
        return read(last.stat().st_mtime) if last.exists() else None

    names = [n for n in (pd.read_parquet(folder / "graph_series.parquet").columns if saved() else []) if n not in ("step", "score", "task", "model")]
    names = sorted(names, key=lambda n: BLOCKS.index(block(n)))
    dropdown = lambda options, value, name, width: dcc.Dropdown(options, value, id=name, clearable=False, style=dict(width=width))
    graph = lambda name: dcc.Graph(id=name, config=dict(displayModeBar=False))
    title = lambda text: html.H2(text, style=dict(fontSize=22, marginTop=28))
    layout = html.Div([
        html.H1("What does the graph do in each phase?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P("Phases come from P(correct) alone. The graph metrics are then compared between them."),
        html.Div([dropdown([dict(label=label(n), value=n) for n in names], "num_edges" if names else None, "g-metric", 380),
                  dropdown({t: tasks.get(t, t) for t in order_task}, "ioi", "g-task", 200),
                  dropdown(order_size, "pythia-1b", "g-model", 160)], style=dict(display="flex", gap=12, flexWrap="wrap", margin="12px 0")),
        title("One setting"), html.P(id="g-note"), graph("g-one"),
        title("The same metric in every size and task"),
        html.P("1: every value of the later phase is higher. -1: every value is lower. 0: the two distributions overlap evenly. Blank: "
               "the setting has no such pair of phases with at least 5 checkpoints each."), graph("g-grid"),
        title("All metrics"), html.Div(id="g-alike"),
        dcc.RadioItems({"model": " group by size", "task": " group by task"}, "model", id="g-order", inline=True, labelStyle=dict(marginRight=18)),
        graph("g-all"), html.P("Orange: higher after the main rise. Blue: lower. Select a cell to see it above.", style=dict(color="#5c5f6b"))])

    def one(metric, task, model):
        series, phases, _, _ = saved()
        d, p = series[task, model], phases[task, model]
        p = p[p.metric == metric].sort_values("phase")
        figure = make_subplots(1, 2, column_widths=[.62, .38], horizontal_spacing=.08, subplot_titles=["Over training", "Distribution in each phase"])
        x = [position(v) for v in d.step]
        figure.add_scatter(x=x, y=d[metric], line=dict(color="#14110f", width=1.5), customdata=d.step, row=1, col=1,
                           hovertemplate="step %{customdata:,}<br>%{y:.4g}<extra></extra>")
        for r in p.itertuples():
            tone = SHADES[(r.phase - 1) % len(SHADES)]
            figure.add_vrect(x0=position(r.first_step), x1=position(r.end_step), fillcolor=tone, opacity=.16, line_width=0, row=1, col=1)
            y = d[metric].iloc[r.first:r.end + (r.end == len(d) - 1)]
            figure.add_box(y=y, name=f"{r.first_step:,} to<br>{r.end_step:,}", boxpoints="all", pointpos=0, jitter=.5, fillcolor="rgba(0,0,0,0)",
                           marker=dict(color=tone, size=4, opacity=.55), line=dict(color=tone, width=2), row=1, col=2)
        figure.update_xaxes(axis, row=1, col=1)
        figure.update_yaxes(gridcolor="#eceef3", zeroline=False)
        figure.update_layout(height=380, showlegend=False, font=font, plot_bgcolor="white", margin=dict(l=60, r=20, t=40, b=60))
        gaps = " Checkpoints before step 1,000 are much closer together, so turnover there is not comparable with later phases." if "churn" in metric else ""
        return figure, f"{label(metric)}: {tasks.get(task, task)}, {model}. {len(p)} phases; medians " + ", ".join(f"{v:.3g}" for v in p["median"]) + "." + gaps

    def grid(metric):
        changes = saved()[2]
        whens = list(dict.fromkeys(changes.when))
        figure = make_subplots(1, 2, horizontal_spacing=.04, shared_yaxes=True,
                               subplot_titles=["Before and after the main rise", "After the main rise and end of training"])
        for i, when in enumerate(whens, 1):
            d = changes[(changes.when == when) & (changes.metric == metric)]
            t = d.pivot(index="task", columns="model", values="overlap").reindex(index=order_task, columns=order_size)
            figure.add_heatmap(z=t.to_numpy(), x=[m[7:] for m in order_size], y=[tasks.get(k, k) for k in order_task], texttemplate="%{z:.1f}",
                               zmin=-1, zmax=1, colorscale=SCALE, showscale=False, xgap=2, ygap=2, row=1, col=i,
                               hovertemplate="%{y}, %{x}<br>%{z:.2f}<extra></extra>", hoverongaps=False)
        figure.update_yaxes(autorange="reversed")
        figure.update_layout(height=290, font=font, plot_bgcolor="white", margin=dict(l=130, r=20, t=40, b=40))
        return figure

    def every(order):
        changes = saved()[2]
        d = changes[changes.when == "across the main rise"]
        t = d.pivot(index="metric", columns=["task", "model"], values="overlap")
        middle = t.median(axis=1)
        rows = [n for b in BLOCKS for n in sorted((n for n in names if block(n) == b), key=lambda n: -middle[n])]
        place = (lambda c: (order_size.index(c[1]), order_task.index(c[0]))) if order == "model" else (lambda c: (order_task.index(c[0]), order_size.index(c[1])))
        columns = sorted(t.columns, key=place)
        outer = [c[1][7:] if order == "model" else tasks.get(c[0], c[0]) for c in columns]
        inner = [tasks.get(c[0], c[0]) if order == "model" else c[1][7:] for c in columns]
        figure = go.Figure(go.Heatmap(z=t.loc[rows, columns].to_numpy(), x=list(range(len(columns))), y=[label(n) for n in rows], zmin=-1, zmax=1,
                                      colorscale=SCALE, showscale=False, xgap=1, ygap=1, customdata=[[[n, *c] for c in columns] for n in rows],
                                      hovertemplate="%{y}<br>%{customdata[1]}, %{customdata[2]}<br>%{z:.2f}<extra></extra>"))
        for k in range(1, len(columns)):
            if outer[k] != outer[k - 1]:
                figure.add_vline(x=k - .5, line=dict(color="#14110f", width=1.5))
        starts = [k for k in range(len(columns)) if not k or outer[k] != outer[k - 1]]
        for a, b in zip(starts, [*starts[1:], len(columns)]):
            figure.add_annotation(x=(a + b - 1) / 2, y=1, yref="paper", yanchor="bottom", text=f"<b>{outer[a]}</b>", showarrow=False)
        seen = 0
        for b in BLOCKS[:-1]:
            seen += sum(block(n) == b for n in rows)
            figure.add_hline(y=seen - .5, line=dict(color="#14110f", width=1.5))
        figure.update_xaxes(tickvals=list(range(len(columns))), ticktext=inner, tickangle=-60, tickfont=dict(size=10))
        figure.update_yaxes(autorange="reversed", tickfont=dict(size=11), dtick=1)
        figure.update_layout(height=190 + 17 * len(rows), font=font, plot_bgcolor="white", margin=dict(l=290, r=20, t=30, b=150))
        return figure

    def similar():
        rows = [html.Tr([html.Th(t, style=dict(textAlign="left", padding="4px 16px 4px 0")) for t in
                         ("How alike are the changes of two settings?", "Same size", "Same task", "Neither")])]
        for when, v in saved()[3].items():
            rows.append(html.Tr([html.Td(f"{when.capitalize()} ({v['settings']} settings)", style=dict(padding="4px 16px 4px 0")),
                                 *(html.Td(f"{v[k]:.2f}") for k in ("same_size", "same_task", "neither"))]))
        return [html.Table(rows, style=dict(margin="8px 0")), html.P("Rank correlation between their changes over all metrics: 1 is identical, 0 is unrelated.")]

    def register(app):
        @app.callback(Output("g-one", "figure"), Output("g-note", "children"), Input("g-metric", "value"), Input("g-task", "value"), Input("g-model", "value"))
        def _one(metric, task, model):
            return one(metric, task, model) if saved() and metric else (go.Figure(), MISSING)

        @app.callback(Output("g-grid", "figure"), Input("g-metric", "value"))
        def _grid(metric):
            return grid(metric) if saved() and metric else go.Figure()

        @app.callback(Output("g-all", "figure"), Output("g-alike", "children"), Input("g-order", "value"))
        def _every(order):
            return (every(order), similar()) if saved() and names else (go.Figure(), MISSING)

        @app.callback(Output("g-metric", "value"), Output("g-task", "value"), Output("g-model", "value"), Input("g-all", "clickData"), prevent_initial_call=True)
        def _pick(click):
            return tuple(click["points"][0]["customdata"]) if click else (no_update,) * 3
    return layout, register
