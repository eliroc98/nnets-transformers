"""Second dashboard, written from scratch: one question per page. Page 1: the phases of each score curve."""
from functools import lru_cache
import json
import math
from pathlib import Path

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from .rule import describe, phases, refits, stretches, transitions
from . import between_page, graph_page, hubs_page, networks, picture_page, splits_page
from .uncertain import content

FLAT, RISING, FALLING, FASTEST = (185, 188, 200), (217, 72, 15), (29, 43, 216), .15
ZONE = "#f7dc9c"
TASKS = {"induction": "Induction", "ioi": "IOI", "greater_than": "Greater-than", "sva": "SVA",
         "gendered_pronoun": "Gendered pronoun"}
FONT = dict(family="Inter, system-ui, sans-serif", size=13, color="#14110f")


def position(step):
    """Checkpoint axis: powers of two evenly spaced before 1,000, then one unit per 1,000 steps (compressed)."""
    return 0. if step == 0 else math.log2(step) + 1 if step < 1000 else 11 + 14 * math.log(step / 1000, 143)


TICKS = [0, 8, 128, 1000, 3000, 10000, 30000, 143000]
AXIS = dict(tickvals=[position(t) for t in TICKS], ticktext=[f"{t // 1000}k" if t >= 1000 else str(t) for t in TICKS],
            showgrid=True, gridcolor="#eceef3", zeroline=False, title="training step")


def color(part):
    """Grey when flat; otherwise stronger for a faster change, on one scale for every setting (score per checkpoint)."""
    if part["direction"] == "flat":
        return "rgb({},{},{})".format(*FLAT)
    share = .25 + .75 * math.sqrt(min(abs(part["rate"]) / FASTEST, 1))
    target = RISING if part["direction"] == "rising" else FALLING
    return "rgb({},{},{})".format(*(round(255 + (c - 255) * share) for c in target))


def words(part, steps):
    return (f"{steps[part['first']]:,} to {steps[part['end']]:,}: {part['direction']}, {part['gain']:+.3f} "
            f"in {part['checkpoints']} checkpoints, fluctuation {part['noise']:.4f}")


def overview(rows, found):
    figure = go.Figure()
    for s in rows:
        steps, p = s["frame"].step.tolist(), found(s["task"], s["model"])
        bars = [(q["first"], q["end"], color(q), f"phase {i}, {words(q, steps)}") for i, q in enumerate(p["phases"], 1)]
        bars += [(c["first"], c["end"], ZONE, f"transition zone, {steps[c['first']]:,} to {steps[c['end']]:,}") for c in p["cuts"] if c["kind"] == "zone"]
        for a, b, fill, text in bars:
            figure.add_bar(y=[s["model"]], x=[position(steps[b]) - position(steps[a])], base=[position(steps[a])], orientation="h",
                           showlegend=False, marker=dict(color=fill, line=dict(color="white", width=2)),
                           hovertemplate=f"{s['model']} · {p['kind']}<br>{text}<extra></extra>")
    figure.update_layout(barmode="overlay", height=70 + 30 * len(rows), margin=dict(l=100, r=20, t=10, b=45), font=FONT,
                         plot_bgcolor="white", xaxis=AXIS, yaxis=dict(autorange="reversed"))
    return figure


def curve(setting, p):
    frame = setting["frame"]
    steps, x, figure = frame.step.tolist(), [position(s) for s in frame.step], go.Figure()
    for part in p["phases"]:
        figure.add_vrect(x0=x[part["first"]], x1=x[part["end"]], fillcolor=color(part), opacity=.18, line_width=0)
    for c in p["cuts"]:
        if c["kind"] == "zone":
            figure.add_vrect(x0=x[c["first"]], x1=x[c["end"]], fillcolor=ZONE, opacity=.6, line_width=0)
        elif c["kind"] == "firm":
            figure.add_vline(x=x[c["at"]], line=dict(color="#14110f", width=1.5))
    figure.add_scatter(x=x, y=frame.score, name="P(correct)", line=dict(color="#14110f", width=1.5), customdata=steps,
                       hovertemplate="step %{customdata:,}<br>%{y:.3f}<extra></extra>")
    figure.add_scatter(x=x, y=p["fit"], line=dict(color="#d9480f", width=2.5, dash="dash"), hoverinfo="skip")
    figure.update_layout(height=360, margin=dict(l=60, r=20, t=30, b=45), font=FONT, plot_bgcolor="white", xaxis=AXIS,
                         yaxis=dict(title="P(correct)", gridcolor="#eceef3"), showlegend=False)
    return figure


def build(settings, cuts, exports="exports/full"):
    app = Dash(__name__, title="Training phases", suppress_callback_exceptions=True)
    tasks = list(dict.fromkeys(s["task"] for s in settings))
    setting = {(s["task"], s["model"]): s for s in settings}

    @lru_cache(None)
    def known(changed):
        return {(c["task"], c["model"]): c for c in json.loads(Path(cuts).read_text())} if changed else {}

    @lru_cache(None)
    def settled(task, model, changed):
        frame, saved = setting[task, model]["frame"], known(changed).get((task, model))
        score, p = frame.score.to_numpy(), phases(frame.step, frame.score)
        out = transitions(p["bends"], saved["refits"] if saved else refits(score))
        found = stretches(out, len(score))
        parts, line = describe(score, sorted({b for _, b in found[:-1]} | {a for a, _ in found[1:]}))
        shown = []
        for a, b in found:
            part = max(parts, key=lambda q: min(q["end"], b) - max(q["first"], a))
            shown.append(dict(part, first=a, end=b, gain=float(line[b] - line[a]), checkpoints=b - a + (b == len(score) - 1)))
        return dict(p, cuts=out, phases=shown, fit=line)

    def found(task, model):
        return settled(task, model, Path(cuts).stat().st_mtime if Path(cuts).exists() else 0)

    ramp = lambda c: "linear-gradient(90deg, {})".format(", ".join(
        "rgb({},{},{})".format(*(round(255 + (v - 255) * k) for v in c)) for k in (.25, 1)))
    key = lambda text, fill: html.Span([html.I(style=dict(background=fill, display="inline-block", width=36, height=14,
                                                          marginRight=6, verticalAlign="middle")), text], style=dict(marginRight=18))
    first = html.Div([
        html.H1("Which phases does each score curve have?", style=dict(fontSize=32, margin="20px 0 8px")),
        html.P("Each phase is a stretch with one steepness and one noise level, so two plateaus in a row differ in how much the score fluctuates. The curve alone decides how many there are and "
               "where they are cut. Flat: no significant change, or less than 1.5 times the fluctuation in that phase. No graph metric is used."),
        html.Div([dcc.Dropdown({t: TASKS.get(t, t) for t in tasks}, tasks[0], id="task", clearable=False, style=dict(width=220))],
                 style=dict(display="flex", gap=12, flexWrap="wrap", margin="12px 0")),
        html.Div([key("flat", "rgb({},{},{})".format(*FLAT)), key("rising, slow to fast", ramp(RISING)),
                  key("falling, slow to fast", ramp(FALLING)), key("transition zone", ZONE)]), dcc.Graph(id="overview", config=dict(displayModeBar=False)),
        html.H2(id="title", style=dict(fontSize=22)), html.Div(id="note"), dcc.Graph(id="curve", config=dict(displayModeBar=False)),
        html.P("Select a bar to see that model. Vertical lines are firm cuts. A transition zone is where the pace clearly changes but the "
               "exact step is uncertain. Cuts that may not exist are left out; see the other tab.", style=dict(color="#5c5f6b"))])
    chosen, choices = networks.Chosen(Path(cuts).parent), networks.available(Path(cuts).parent)
    third, fourth, register = graph_page.build(settings, chosen, TASKS, position, FONT)
    fifth, register_splits = splits_page.build(settings, Path(cuts).parent, TASKS, position, AXIS, FONT)
    sixth, register_between = between_page.build(chosen, TASKS, graph_page.COLORS, FONT, list(dict.fromkeys(s["model"] for s in settings)))
    seventh, register_hubs = hubs_page.build(chosen, TASKS, graph_page.COLORS, position, FONT, list(dict.fromkeys(s["model"] for s in settings)))
    eighth, register_picture = picture_page.build(settings, exports, chosen, TASKS, graph_page.COLORS, position, AXIS, FONT)
    menu = html.Label(["Networks (for the graph and hub tabs; the phases are the same for all)", dcc.Dropdown(choices, next(iter(choices), None), id=networks.MENU, clearable=False, persistence=True,
                       style=dict(width=380))], style=dict(display="block", marginBottom=14))
    app.layout = html.Main([menu, dcc.Tabs([dcc.Tab(first, label="Phases", value="phases"),
                                      dcc.Tab(fifth, label="How the splits are found", value="splits"),
                                      dcc.Tab(html.Div(id="uncertain"), label="Uncertain cuts", value="uncertain"),
                                      dcc.Tab(third, label="The graph in each phase", value="graph"),
                                      dcc.Tab(sixth, label="Similarity between phases", value="between"),
                                      dcc.Tab(fourth, label="Similarity between settings", value="similarity"),
                                      dcc.Tab(seventh, label="Hubs", value="hubs"),
                                      dcc.Tab(eighth, label="Network picture", value="picture")],
                                     id="tab", value="phases", persistence=True)],
        style=dict(maxWidth=1400, margin="auto", padding=24, fontFamily=FONT["family"], color=FONT["color"]))

    @app.callback(Output("overview", "figure"), Input("task", "value"))
    def _overview(task):
        return overview([s for s in settings if s["task"] == task], found)

    @app.callback(Output("curve", "figure"), Output("title", "children"), Output("note", "children"),
                  Input("task", "value"), Input("overview", "clickData"))
    def _curve(task, click):
        model = click["points"][0]["y"] if click else None
        rows = [s for s in settings if s["task"] == task]
        s = next((s for s in rows if s["model"] == model), rows[-1])
        p, steps = found(task, s["model"]), s["frame"].step.tolist()
        rows = [(q["first"], words(q, steps)) for q in p["phases"]] + [
            (c["first"] + .5, f"{steps[c['first']]:,} to {steps[c['end']]:,}: transition zone") for c in p["cuts"] if c["kind"] == "zone"]
        note = [html.B(f"{p['kind'].capitalize()}, {len(p['phases'])} phases."),
                html.Ul([html.Li(text) for _, text in sorted(rows)], style=dict(margin="6px 0"))]
        return curve(s, p), f"{TASKS.get(task, task)}, {s['model']}", note

    @app.callback(Output("uncertain", "children"), Input("tab", "value"))
    def _uncertain(tab):
        return content(cuts, settings, TASKS, FONT) if tab == "uncertain" else None
    register(chosen.follow(app))
    register_splits(app)
    register_between(chosen.follow(app))
    register_hubs(chosen.follow(app))
    register_picture(chosen.follow(app), app)
    return app
