"""Page 5: how the splits are found and every check they went through. Reads the results of splits/ and robustness/."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from dash.exceptions import PreventUpdate

from .rule import PRICE, describe

INK, SOFT, GRID, TOTAL, ERROR, COST, EARLY, LATE = "#14110f", "#5c5f6b", "#eceef3", "#d9480f", "#1d2bd8", "#8a8d99", "#1d2bd8", "#d9480f"
CHECKS = {"price 2": "Cheaper cuts (price 2 instead of 3)", "price 4": "Dearer cuts (price 4)",
          "shortest phase 2": "Phases may last 2 checkpoints", "shortest phase 5": "Phases must last 5 checkpoints",
          "dips kept": "Brief dips kept", "time in steps": "Time in steps, not checkpoints",
          "other random refits": "Other random refits", "refits on 80%": "Refits on 80% of the checkpoints",
          "stop at step 100k": "Training stopped at step 100,000", "every other checkpoint": "Every other checkpoint from step 1,000",
          "noise": "Fresh noise around the fit, 20 times", "margin": "Margin instead of P(correct)",
          "accuracy": "Accuracy instead of P(correct), 4 tasks"}
KIND = {"firm": "firm", "zone": "zone", "merged": "dropped"}
FILES = ["splits/numbers.json", *(f"splits/{f}.csv" for f in ("cuts", "gains", "methods", "even", "simulated")),
         *(f"robustness/{f}.csv" for f in ("method", "noise", "scores", "cuts")), "cuts.json"]


def table(head, rows, bold=()):
    cell = lambda tag, v, strong=False: tag(v, style=dict(textAlign="left", padding="5px 20px 5px 0", verticalAlign="top", borderBottom=f"1px solid {GRID}",
                                                         fontWeight=600 if strong or tag is html.Th else 400))
    return html.Div(html.Table([html.Thead(html.Tr([cell(html.Th, h) for h in head])),
                                html.Tbody([html.Tr([cell(html.Td, v, i in bold) for v in r]) for i, r in enumerate(rows)])],
                               style=dict(borderCollapse="collapse", margin="10px 0")), style=dict(overflowX="auto"))


def numbers(row, picked, font):
    """Error, price and their sum against the number of cuts."""
    n = list(range(len(row["numbers"])))
    error, price = ([q[k] for q in row["numbers"]] for k in ("error", "price"))
    total, figure = [e + p for e, p in zip(error, price)], go.Figure()
    for y, name, tone, dash, width in ((error, "error of the phases", ERROR, "solid", 2), (price, "price of the cuts", COST, "dash", 2),
                                       (total, "score = error + price", TOTAL, "solid", 3)):
        figure.add_scatter(x=n, y=y, name=name, mode="lines+markers", line=dict(color=tone, width=width, dash=dash), marker=dict(size=8),
                           hovertemplate=f"%{{x}} cuts<br>{name}: %{{y:.1f}}<extra></extra>")
    best = row["chosen"]
    figure.add_scatter(x=[best], y=[total[best]], mode="markers+text", text=["lowest score"], textposition="top center", hoverinfo="skip", showlegend=False,
                       marker=dict(size=17, color="rgba(0,0,0,0)", line=dict(color=TOTAL, width=3)))
    if picked != best:
        figure.add_vline(x=picked, line=dict(color=INK, width=1, dash="dot"))
    figure.update_layout(height=360, margin=dict(l=60, r=10, t=30, b=45), font=font, plot_bgcolor="white", legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                         xaxis=dict(title="number of cuts", dtick=1, showgrid=False), yaxis=dict(title="lower is better", gridcolor=GRID, zeroline=False))
    return figure


def split(frame, cuts, position, axis, font):
    steps, x = frame.step.tolist(), [position(s) for s in frame.step]
    parts, line = describe(frame.score.to_numpy(float), [steps.index(c) for c in cuts])
    figure = go.Figure()
    figure.add_scatter(x=x, y=frame.score, line=dict(color=INK, width=1), opacity=.6, customdata=steps, hovertemplate="step %{customdata:,}<br>%{y:.3f}<extra></extra>")
    for p in parts:
        last = p["end"] + (p is parts[-1])
        i = slice(p["first"], last + (p is not parts[-1]))
        words = f"{steps[p['first']]:,} to {steps[p['end']]:,}<br>{p['direction']}, {p['gain']:+.3f}<br>fluctuation {p['noise']:.4f}"
        figure.add_scatter(x=[*x[i], *x[i][::-1]], y=[*(line[i] + p["noise"]), *(line[i] - p["noise"])[::-1]], fill="toself", mode="lines",
                           line=dict(width=0), fillcolor="rgba(217,72,15,.22)", hoverinfo="skip")
        figure.add_scatter(x=x[i], y=line[i], mode="lines", line=dict(color=TOTAL, width=2.5), hovertemplate=words + "<extra></extra>")
    for c in cuts:
        figure.add_vline(x=position(c), line=dict(color=INK, width=1))
    figure.update_layout(height=360, margin=dict(l=60, r=10, t=30, b=45), font=font, plot_bgcolor="white", showlegend=False, xaxis=axis,
                         yaxis=dict(title="P(correct)", gridcolor=GRID, zeroline=False))
    return figure


def found_again(method, noise, scores):
    """[(label, share up to step 8,000, share after, cuts)] for every check."""
    d = pd.concat([method, noise.assign(variant="noise"), scores])
    share = d.groupby(["variant", d.step <= 8000]).found.mean().unstack()
    every = d.groupby("variant").found.mean()
    return [(text, share.loc[k].get(True), share.loc[k].get(False), every[k]) for k, text in CHECKS.items() if k in share.index]


def checks(rows, font):
    rows = rows[::-1]
    figure, y = go.Figure(), [r[0] for r in rows]
    for a, b, label in ((r[1], r[2], r[0]) for r in rows):
        figure.add_scatter(x=[a, b], y=[label, label], mode="lines", line=dict(color="#d5d7df", width=2), hoverinfo="skip", showlegend=False)
    for i, name, tone, symbol in ((1, "cuts up to step 8,000", EARLY, "circle"), (2, "later cuts", LATE, "diamond")):
        figure.add_scatter(x=[r[i] for r in rows], y=y, name=name, mode="markers", marker=dict(size=11, color=tone, symbol=symbol, line=dict(color="white", width=1.5)),
                           hovertemplate="%{y}<br>" + name + ": %{x:.0%} found again<extra></extra>")
    figure.add_vline(x=.8, line=dict(color="#9a9daa", width=1, dash="dot"))
    figure.update_layout(height=70 + 32 * len(rows), margin=dict(l=10, r=20, t=30, b=45), font=font, plot_bgcolor="white",
                         legend=dict(orientation="h", y=1.01, yanchor="bottom"),
                         xaxis=dict(title="share of the cuts found again within 3 checkpoints", tickformat=".0%", range=[0, 1.03], gridcolor=GRID, zeroline=False),
                         yaxis=dict(automargin=True, showgrid=False, ticksuffix="  "))
    return figure


def build(settings, results, tasks, position, axis, font):
    results, frames = Path(results), {(s["task"], s["model"]): s["frame"] for s in settings}
    files, memo = [results / f for f in FILES], {}

    def saved():
        if not all(f.exists() for f in files):
            return None
        changed = tuple(f.stat().st_mtime for f in files)
        if memo.get("changed") != changed:
            read = lambda f: json.loads(f.read_text()) if f.suffix == ".json" else pd.read_csv(f)
            data = {f"{f.parent.name}/{f.stem}" if f.parent != results else f.stem: read(f) for f in files}
            s = data["robustness/scores"]  # accuracy is constant for induction, so it cannot have cuts
            data["robustness/scores"] = s[(s.variant != "accuracy") | (s.task != "induction")]
            memo.update(changed=changed, data=data)
        return memo["data"]

    models = list(dict.fromkeys(s["model"] for s in settings))
    models.sort(key=lambda m: float(m[7:-1]) * (1000 if m.endswith("b") else 1))
    chart = lambda **k: dcc.Graph(config=dict(displayModeBar=False), **k)
    h2 = lambda text: html.H2(text, style=dict(fontSize=22, marginTop=34))
    soft = lambda text: html.P(text, style=dict(color=SOFT))
    layout = html.Div([
        html.H1("How are the phases found, and can we trust them?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P(["A good phase has ", html.B("one steepness and one noise level"), ". Steepness includes direction, so a rise followed by a fall is two phases."]),
        html.Ol([html.Li("Fit connected straight lines to P(correct), one per phase, and measure how much the score fluctuates around each line."),
                 html.Li("Add up the error of all phases. A phase's error is its number of checkpoints times the log of its fluctuation; neighbouring checkpoints that move together count less."),
                 html.Li(f"Add a price for every cut: {PRICE:g} × log(number of checkpoints), about 15. A cut adds three numbers: a position, a steepness and a noise level."),
                 html.Li("Keep the split with the lowest total. The curve decides how many phases there are.")]),
        h2("1. One setting: why this many phases?"),
        html.Div([dcc.Dropdown({t: tasks.get(t, t) for t in dict.fromkeys(s["task"] for s in settings)}, settings[0]["task"], id="s-task", clearable=False, style=dict(width=220)),
                  dcc.Dropdown(models, "pythia-1b", id="s-model", clearable=False, style=dict(width=180))], style=dict(display="flex", gap=12, flexWrap="wrap", margin="12px 0")),
        soft("Select a number of cuts on the left to see that split on the right. The band is the fluctuation of each phase. Lines look curved only because later steps are drawn closer together."),
        html.Div([html.Div(chart(id="s-numbers"), style=dict(flex="1 1 480px", minWidth=0)), html.Div(chart(id="s-split"), style=dict(flex="1 1 560px", minWidth=0))],
                 style=dict(display="flex", gap=16, flexWrap="wrap")), html.Div(id="s-cuts"), html.Div(id="s-all")])

    def cuts_table(data, task, model):
        mine = lambda d: d[(d.task == task) & (d.model == model)].set_index("at")
        saves, gains, solid = (mine(data[k]) for k in ("splits/cuts", "splits/gains", "robustness/cuts"))
        other = mine(data["robustness/scores"])
        entry = next(c for c in data["cuts"] if (c["task"], c["model"]) == (task, model))
        fate, rows, bold = {c["at"]: c for c in entry["cuts"]}, [], []
        steps, share = frames[task, model].step.tolist(), lambda v: f"{v:.0%}"
        for t in entry["transitions"]:
            for at in [t["at"], *t.get("also", [])]:
                f, kept = fate[at], at in solid.index
                also = lambda v: {True: "yes", False: "no"}.get(next(iter(other[other.variant == v].found.get([at], [])), None), "–") if at in other.index else "–"
                where = f"{steps[t['first']]:,} to {steps[t['end']]:,}" if t["kind"] == "zone" else "–"
                rows.append([f"{steps[at]:,}", KIND[t["kind"]], where, f"{saves.saves[at]:.0f}" if at in saves.index else "–", share(f["returns"]), share(f["returns"] + f["moves"]),
                             share(solid.method[at]) if kept else "–", share(solid.noise[at]) if kept else "–", also("margin"), also("accuracy"),
                             f"{gains.gain[at]:+.0f}" if at in gains.index else "–", ("yes" if solid.solid[at] else "not all") if kept else "–"])
        return html.Div([table(["Cut at step", "Used as", "Zone", "Error it saves", "Same place in refits", "Anywhere in refits", "Other method choices", "Fresh noise",
                                "In margin", "In accuracy", "Held-out gain", "Passes both checks"], rows),
                         soft("Error it saves: how much the error would rise without this cut, against its price of about 15. Refits: 40 fits on a random 90% of the checkpoints; "
                              "a firm cut returns to the same place in at least 80%, a zone returns in at least 80% but moves, and the rest are dropped. "
                              "Held-out gain: how much better hidden checkpoints are predicted with the cut than without it; above 0 is better. "
                              "Passes both checks: found again in at least 80% of the other method choices and of the fresh-noise curves.")])

    def everything(data):
        simulated, methods, even, solid = data["splits/simulated"], data["splits/methods"], data["splits/even"], data["robustness/cuts"]
        sim, mean = simulated.groupby("method")[["found", "extra"]].mean(), methods.groupby("method", sort=False).mean(numeric_only=True)
        flat = even.assign(steep=even.p_steepness < .05, noise=even.p_noise < .05).groupby("method")[["steep", "noise"]].mean()
        pick = lambda t, m, c, f: format(t.loc[m, c], f) if m in t.index and pd.notna(t.loc[m, c]) else "–"
        rows = [[m, pick(mean, m, "cuts", ".1f"), pick(sim, m, "found", ".0%"), pick(sim, m, "extra", ".0%"), pick(mean, m, "surprise 3", ".2f"), pick(mean, m, "surprise 12", ".2f"),
                 pick(mean, m, "error 3", ".2f"), pick(mean, m, "error 12", ".2f"), pick(flat, m, "steep", ".0%"), pick(flat, m, "noise", ".0%"), pick(mean, m, "stable", ".0%")] for m in mean.index]
        by = simulated.groupby(["curve", "method"], sort=False)[["found", "extra"]].mean()
        names = [m for m in mean.index if m in sim.index]
        curves = [[c, *(f"{'–' if pd.isna(by.loc[(c, m), 'found']) else format(by.loc[(c, m), 'found'], '.0%')} / {by.loc[(c, m), 'extra']:.0%}" for m in names)] for c in simulated.curve.unique()]
        kinds = pd.Series([t["kind"] for c in data["cuts"] for t in c["transitions"]]).value_counts()
        again = found_again(data["robustness/method"], data["robustness/noise"], data["robustness/scores"])
        return html.Div([
            h2("2. All 50 settings: do the cuts survive other choices?"),
            html.P(f"{kinds.get('firm', 0)} firm cuts, {kinds.get('zone', 0)} transition zones and {kinds.get('merged', 0)} dropped. "
                   f"Of the {len(solid)} cuts used, {solid.solid.sum()} pass both checks (at least 80% of the other method choices and of the fresh-noise curves)."),
            chart(figure=checks(again, font)),
            soft("Every row changes one thing and finds the cuts again. Early cuts are not independent evidence: all tasks of a model change at about the same time then."),
            h2("3. Is this method better than the others?"),
            table(["Method", "Cuts per setting", "True cuts found", "Curves with a false cut", "Surprise, gaps of 3", "Surprise, gaps of 12", "Error, gaps of 3", "Error, gaps of 12",
                   "Uneven steepness", "Uneven noise", "Stable cuts"], rows, bold=[0]),
            soft("True and false cuts: 280 simulated curves with known phases. Surprise and error: checkpoints hidden in blocks of 3 or 12 and predicted from cuts found on the rest; lower is better. "
                 "Surprise uses both the line and the noise of the phase, so it matches the definition above; error uses the line only. "
                 "Uneven: phases of at least 12 checkpoints whose two halves differ in steepness or noise; about 5% would by chance. Stable: cuts that return in at least 80% of 10 refits."),
            html.Details([html.Summary("Simulated curves one by one: true cuts found / curves with a false cut"), table(["Curve", *names], curves)], style=dict(margin="14px 0"))])

    def register(app):
        @app.callback(Output("s-numbers", "figure"), Output("s-split", "figure"), Input("s-task", "value"), Input("s-model", "value"),
                      Input("s-numbers", "clickData"), Input("tab", "value"))
        def _one(task, model, click, tab):
            from dash import ctx
            data = saved() if tab == "splits" else None
            row = next((r for r in data["splits/numbers"] if (r["task"], r["model"]) == (task, model)), None) if data else None
            if row is None:
                raise PreventUpdate
            picked = row["chosen"]
            if click and "s-numbers.clickData" in ctx.triggered_prop_ids:
                picked = min(int(click["points"][0]["x"]), len(row["numbers"]) - 1)
            return numbers(row, picked, font), split(frames[task, model], row["numbers"][picked]["cuts"], position, axis, font)

        @app.callback(Output("s-cuts", "children"), Input("s-task", "value"), Input("s-model", "value"), Input("tab", "value"))
        def _cuts(task, model, tab):
            if tab != "splits":
                raise PreventUpdate
            if not saved():
                return "Some results are missing: run splits/evaluate.py in the results folder and scripts/phase_robustness/check.py first."
            return cuts_table(saved(), task, model) if (task, model) in frames else "This setting has no score."

        @app.callback(Output("s-all", "children"), Input("tab", "value"))
        def _all(tab):
            return everything(saved()) if tab == "splits" and saved() else None
    return layout, register
