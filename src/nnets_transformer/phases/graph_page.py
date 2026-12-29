"""Pages 3 and 4: the distribution of every graph metric in every phase, and how alike they are between settings."""
from functools import lru_cache
import json

from dash import Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .networks import place, stamp
from .changes import FORM, named
from .graph import GAPS, GROUPS, KINDS, UNCLEAR, block

COLORS = dict(zip(KINDS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])) | {UNCLEAR: "#6b6f7d"}
LINES = {False: ("different task", "#257de0"), True: ("same task", "#f47230")}
INK, SOFT, ZONE, LEFT, ROW = "#14110f", "#5c5f6b", "#d5d7de", 212, 92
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
        return f"{WHO[who.removesuffix(' / chance')]}{' / chance' * who.endswith(' / chance')}, {how}"
    return dict(node_fraction="Active share of nodes", edges_per_node="Edges per node").get(name, name)


def number(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def clear(changes, metric):
    """[(what, sign)] of the clear changes in one row of the table of changes."""
    return [(k, int(changes.at[metric, k])) for k in ("level", "spread", "drift") if changes.at[metric, k]]


def summary(changes):
    """[(what happens, to which metrics, what it means)]: all clear changes of one transition, alike ones put together."""
    order, groups = dict(zip(GROUPS[1:], range(3))), {}
    for metric in sorted(changes.index, key=lambda n: order[block(n)]):
        kind, text = block(metric), label(metric)
        if kind == "Hub composition":
            part, where = text.removeprefix("Share of ").replace("MLP", "MLPs"), hubs(metric[10:].split("/")[0])
        elif kind == "Hub turnover":
            part, where = "hub turnover", hubs(metric[11:])
        else:
            part, _, where = text.replace(" / chance", "").partition(", ")
            part = part if part == "PageRank" else part[0].lower() + part[1:]
        for what, sign in clear(changes, metric):
            if what != "level":
                key = 3 + (what == "drift"), FORM[what, sign][0], FORM[what, sign][2]
            elif kind == "Hub composition":
                key = 2, part[0].upper() + part[1:] + (" take over" if sign > 0 else " step back"), named(metric, sign)[1]
            elif kind == "Hub turnover":
                key = 1, "Hubs " + ("reshuffle" if sign > 0 else "settle"), named(metric, sign)[1]
            else:
                key = 0, *named(metric, sign)
            alone = what == "level" and kind != "Topology"  # the component is already in the name
            groups.setdefault(key, {}).setdefault("" if alone else part, []).append(where)
    say = lambda part, where: f"{part} ({', '.join(where)})" if any(where) else part
    return [(verb, items[""] if "" in items else [say(*v) for v in items.items()], means) for (_, verb, means), items in sorted(groups.items(), key=lambda v: v[0][0])]


def hubs(name):
    return name.replace("_", "-").replace("pagerank", "PageRank")


def density(x, grid):
    """Gaussian density with its highest point at 1; the bandwidth has a floor so that a constant metric is a thin spike."""
    iqr = np.subtract(*np.quantile(x, [.75, .25])) / 1.34
    width = max(.9 * min(x.std(), iqr or x.std()) * len(x) ** -.2, .012)
    d = np.exp(-.5 * ((grid[:, None] - x) / width) ** 2).sum(1)
    return d / d.max()


def build(settings, folder, tasks, position, font):
    """(layout of page 3, layout of page 4, register callbacks)"""
    folder = place(folder)
    order_task, order_size = (list(dict.fromkeys(s[k] for s in settings)) for k in ("task", "model"))
    title = lambda t: tasks.get(t, t)

    @lru_cache(4)
    def read(changed):
        series = {k: d.reset_index(drop=True) for k, d in pd.read_parquet(folder / "graph_series.parquet").groupby(["task", "model"])}
        return series, pd.read_parquet(folder / "graph_phases.parquet"), pd.read_parquet(folder / "graph_gaps.parquet"), json.loads((folder / "graph_similarity.json").read_text()), pd.read_parquet(folder / "graph_changes.parquet")

    def dips():
        path = folder / "dips.csv"
        return {(r.task, r.model): r for r in pd.read_csv(path).itertuples()} if path.exists() else {}

    def saved():
        last = folder / "graph_similarity.json"  # written last
        return read(stamp(last)) if last.exists() else None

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
        series, table, *_ = saved()
        figure, low = columns(200, 28), dips()
        for c, task in enumerate(order_task, 1):
            d = series[task, model]
            found = parts(table, task, model)
            bands = [(r.first_step, r.end_step, COLORS[r.kind], .3, str(r.phase), f"phase {r.phase}, {r.kind.lower()}") for r in found]
            bands += [(p.end_step, q.first_step, ZONE, .8, "?", "transition, exact cut uncertain") for p, q in zip(found, found[1:]) if q.first > p.end]
            says = [next(w for a, b, *_, w in reversed(sorted(bands)) if a <= v <= b) for v in d.step]
            # the curve comes first: plotly leaves out rectangles of a panel that is still empty
            figure.add_scatter(x=[position(v) for v in d.step], y=d.score, line=dict(color=INK, width=1.5), customdata=list(zip(d.step, says)),
                               hovertemplate="step %{customdata[0]:,}<br>P(correct) %{y:.3f}<br>%{customdata[1]}<extra></extra>", row=1, col=c)
            if (task, model) in low:
                r = low[task, model]
                figure.add_scatter(x=[position(r.step)], y=[r.score - .05], mode="markers", marker=dict(symbol="triangle-up", size=10, color=INK),
                                   hovertemplate=f"brief dip at step {r.step:,}<br>P(correct) {r.score:.3f}, {r.start:.3f} before<extra></extra>", row=1, col=c)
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

    def happens(model):
        """What clearly changes at every transition, one column per task."""
        table, changed, boxes = saved()[1], saved()[4], []
        for task in order_task:
            found, lines = parts(table, task, model), []
            for p, q in zip(found, found[1:]):
                d = changed[(changed.task == task) & (changed.model == model) & (changed.phase == q.phase)].set_index("metric")
                dot = lambda r: html.Span(str(r.phase), style=dict(background=COLORS[r.kind], color="white", borderRadius=9, padding="0 6px", fontWeight=700))
                short = min(p.checkpoints, q.checkpoints)
                lines += [html.Div([dot(p), " → ", dot(q), html.B(f" {p.kind} → {q.kind.lower()}")], style=dict(margin="12px 0 3px")),
                          *(html.Div([html.B(verb), ": " + ", ".join(items)], title=means, style=dict(margin="2px 0", paddingLeft=10, textIndent=-10)) for verb, items, means in summary(d)),
                          *([] if summary(d) else [html.Div("No clear change", style=dict(color=SOFT))]),
                          *([html.Div(f"Only {short} checkpoints in one phase: fluctuation not judged", style=dict(color=SOFT, fontSize=11))] if short < 5 else [])]
            boxes.append(html.Div([html.B(title(task)), *lines]))
        return html.Div(boxes, style=dict(display="grid", gridTemplateColumns=f"repeat({len(order_task)}, 1fr)", gap=18, marginLeft=LEFT - 10, fontSize=12.5, lineHeight=1.35))

    def ridges(model, names):
        series, table, *_, changed = saved()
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
        changed = changed[(changed.model == model) & changed.metric.isin(names)].set_index(["task", "phase", "metric"]).sort_index()
        for c, task in enumerate(order_task, 1):  # what clearly changed from the phase before
            d = table[(table.task == task) & (table.model == model) & table.metric.isin(names)].sort_values("phase")
            for n, q in d.groupby("metric"):
                q, row = list(q.itertuples()), names.index(n)
                for before, now in zip(q, q[1:]):
                    what = clear(changed.loc[(task, now.phase)], n)
                    words = [named(n, s) if k == "level" else (FORM[k, s][0], "the metric " + FORM[k, s][2]) for k, s in what]
                    short = " ".join(named(n, s)[0] if k == "level" else FORM[k, s][1] for k, s in what)
                    arrows.append((c, short, -(row + .2 + step * (now.phase - .5) - step * .15), COLORS[now.kind] if what else "#c3c6d0",
                                   "".join(f"<b>{a}</b>: {b}<br>" for a, b in words) + ("" if what else "No clear change<br>") + f"{label(n)}, phase {before.phase} to {now.phase} ({before.kind.lower()} to {now.kind.lower()})<br>distance {now.moved:.2f}"
                                   f"<br>median {before.median:.4g} to {now.median:.4g}"))
        for c in range(1, len(order_task) + 1):
            _, says, y, tone, text = zip(*(a for a in arrows if a[0] == c)) if any(a[0] == c for a in arrows) else [()] * 5
            figure.add_scatter(x=[1.07] * len(says), y=y, mode="markers+text", text=says, textposition="middle right", textfont=dict(size=11, color=INK),
                               hovertext=text, hovertemplate="%{hovertext}<extra></extra>", marker=dict(size=6, color=tone), row=1, col=c)
        for c, trace in dots:  # above every ridge
            figure.add_trace(trace, row=1, col=c)
        for row, n in enumerate(names):
            low, high = scale[n]
            figure.add_annotation(x=0, xref="paper", xanchor="right", xshift=-12, y=-(row + .5), yref="y", align="right", showarrow=False,
                                  text=f"{label(n)}<br><span style='font-size:11px;color:{SOFT}'>{number(low)} to {number(high)}</span>")
            if row:
                figure.add_hline(y=-row - .02, line=dict(color="#dfe1e8", width=1))
        figure.update_xaxes(range=[-.03, 2.05], showticklabels=False, showgrid=False, zeroline=False, showline=False)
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
                html.H2("What clearly changes from one phase to the next", style=dict(fontSize=20, margin="26px 0 4px")), html.P("Every clear change, for each task. In brackets: the kind of hub, or whether it is the mean or the median over nodes. Hover for the meaning.", style=dict(color=SOFT, margin="0 0 10px")), happens(model),
                *(html.Section([html.H2(name, style=dict(fontSize=20, margin="26px 0 4px")), chart(ridges(model, names))]) for name, names in groups.items())]

    def gaps():
        _, _, table, summary, _ = saved()
        kinds = [k for k in KINDS if k in summary[GROUPS[0]]]
        figure = make_subplots(len(GROUPS), len(kinds), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=.015, vertical_spacing=.03)
        for row, group in enumerate(GROUPS, 1):
            for c, kind in enumerate(kinds, 1):
                for same, (name, tone) in LINES.items():
                    d = table[(table.group == group) & (table.kind == kind) & (table.same_task == same)]
                    x, band = [GAPS.index(g) for g in d.gap], f"rgba({int(tone[1:3], 16)},{int(tone[3:5], 16)},{int(tone[5:], 16)},.16)"
                    figure.add_scatter(x=x + x[::-1], y=[*d.high, *d.low[::-1]], fill="toself", fillcolor=band, line=dict(width=0), mode="lines",
                                       hoverinfo="skip", showlegend=False, row=row, col=c)
                    figure.add_scatter(x=x, y=d.distance, name=name, legendgroup=name, showlegend=row == c == 1, mode="lines+markers",
                                       line=dict(color=tone, width=2), marker=dict(size=7, line=dict(color="white", width=1)),
                                       customdata=d[["gap", "low", "high", "pairs"]], row=row, col=c,
                                       hovertemplate=f"{kind}, {name}<br>size gap: %{{customdata[0]}}<br>distance %{{y:.2f}} (%{{customdata[1]:.2f}} to "
                                                     "%{customdata[2]:.2f})<br>%{customdata[3]} pairs<extra></extra>")
                figure.add_hline(y=summary[group]["any two"], line=dict(color="#9a9daa", width=1, dash="dot"), row=row, col=c)
                if row == 1:
                    figure.add_annotation(x=2, y=1, yref="y domain", yanchor="bottom", yshift=6, showarrow=False, row=row, col=c,
                                          text=f"<b>{kind}</b> ({summary[group][kind]['settings']} settings)")
            figure.update_yaxes(title=f"<b>{group}</b><br>distance", row=row, col=1)
        figure.update_xaxes(range=[-.3, len(GAPS) - .7], tickvals=list(range(len(GAPS))), ticktext=["same", "<3×", "3–10×", "10–50×", ">50×"],
                            showgrid=False, zeroline=False)
        figure.update_xaxes(title="size gap", row=len(GROUPS))
        figure.update_yaxes(range=[0, 1.08 * table.high.max()], gridcolor="#eceef3", zeroline=False)
        figure.update_layout(height=860, font=font, plot_bgcolor="white", margin=dict(l=80, r=10, t=70, b=50),
                             legend=dict(orientation="h", x=0, y=1.05, yanchor="bottom"))
        return figure

    def similarity(tab):
        if tab != "similarity":
            return None
        if not saved():
            return MISSING
        rows = {k: v for k, v in saved()[3][GROUPS[0]].items() if k in KINDS}
        cells = lambda tag, items: html.Tr([tag(v, style=dict(textAlign="left", padding="4px 22px 4px 0")) for v in items])
        chance = lambda p: "p < 0.001" if p < .001 else f"p = {p:.3f}"
        means = html.Table([cells(html.Th, ["Mean distance, all metrics", "Settings", "Same size", "Same task", "Neither"]), *(
            cells(html.Td, [k, v["settings"], f"{v['same_size']:.2f} ({chance(v['p_size'])})", f"{v['same_task']:.2f} ({chance(v['p_task'])})",
                            f"{v['neither']:.2f}"]) for k, v in rows.items())], style=dict(margin="10px 0"))
        return [chart(gaps()), means]

    heading = lambda text: html.H1(text, style=dict(fontSize=32, margin="20px 0 8px"))
    line = dict(display="flex", gap=24, flexWrap="wrap", alignItems="center", margin="12px 0")
    ridge_layout = html.Div([
        heading("What does the graph look like in each phase?"),
        html.P("One column per task, one row per metric. Each ridge is the distribution of the metric over the checkpoints of one phase; "
               "phases come from P(correct) alone and are numbered in order. The colour says what the score does in them."),
        html.Div([dcc.Dropdown(order_size, "pythia-1b", id="g-model", clearable=False, style=dict(width=180)),
                  html.Div([key(k) for k in [*KINDS, "Transition"]])], style=line),
        html.P("Start: the beginning, while the score has hardly changed. Fast rise: more than 3.3% of the setting's whole score range per checkpoint. After it: slow rise, plateau or fall. Plateau: no clear change, meaning less than 1.5 times the fluctuation in that phase, or less than 2% of the range. A black triangle marks a brief dip just before the fast rise; it lasts one or two checkpoints, too few for a phase. Transition (?): the pace changes here but the exact step is uncertain, so these checkpoints are in no ridge. A solid line is a cut that passed the robustness checks, a dashed one did not pass all of them.", style=dict(color=SOFT)),
        html.P("The five tasks share one scale per metric, shown under its name; it covers the middle 96% of each phase. Every ridge has the same height. "
               "Left is low, right is high, and a filled dot marks the median. Phases with fewer than 5 checkpoints show one open circle per checkpoint and no ridge. "
               "/ chance: divided by the value in random graphs with the same nodes, number of edges and strengths, placed on the connections the architecture allows; 1 is what chance gives. The words on the right name what clearly changed from the phase before; a grey dot means no clear change. ↔ more unstable, ›‹ steadier, ↗ ↘ starts drifting up or down. Hover for the meaning and the distance. A clear change is one that survives a test that treats neighbouring checkpoints as related, with a false discovery rate of 5% per setting, and is large: the values of the two phases overlap little, or the fluctuation differs by at least 1.5 times. Fluctuation needs 5 checkpoints in both phases and drift 8. These names describe training in general: another task's phases often give the same ones. Turnover before step 1,000 is not comparable with later, because those checkpoints are much closer together.",
               style=dict(color=SOFT)), html.Div(id="g-ridges")])
    similar_layout = html.Div([
        heading("Is the same kind of phase alike across sizes and tasks?"),
        html.P("Each point is the mean distance between two settings in the same kind of phase; lower is more alike. A rising line means that sizes "
               "differ. A gap between the two lines means that the task matters."),
        html.Div(id="g-similarity"),
        html.P("Distance is the Wasserstein distance: how far the values of one distribution must move to turn it into the other. Each metric is divided by "
               "its standard deviation over all settings and kinds of phase, then averaged. The dotted line is the distance between any two phases. Shaded: 95% interval, from resampling settings. The same task and the same size is the setting itself, so that point does not exist. Short phases look further apart, because few checkpoints describe a distribution poorly. If a "
               "setting has two phases of one kind, their checkpoints are put together.", style=dict(color=SOFT))])

    def register(app):
        app.callback(Output("g-ridges", "children"), Input("g-model", "value"))(ridge_page)
        app.callback(Output("g-similarity", "children"), Input("tab", "value"))(similarity)
    return ridge_layout, similar_layout, register
