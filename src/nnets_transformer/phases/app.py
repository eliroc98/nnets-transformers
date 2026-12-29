"""Second dashboard, written from scratch: one question per page. Page 1: the phases of each score curve."""
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from .rule import CROSSINGS, phases, smooth

COLORS = {"before": "#b9bcc8", "learning": "#d9480f", "after": "#1d2bd8", "none": "#e9eaf0"}
TASKS = {"induction": "Induction", "ioi": "IOI", "greater_than": "Greater-than", "sva": "SVA",
         "gendered_pronoun": "Gendered pronoun"}
HOW = {"stay": "Crosses and stays above", "sustained": "Stays above for 5 checkpoints", "first": "First time above"}
FONT = dict(family="Inter, system-ui, sans-serif", size=13, color="#14110f")


def position(step):
    """Checkpoint axis: powers of two evenly spaced before 1,000, then one unit per 1,000 steps (compressed)."""
    import math
    return 0. if step == 0 else math.log2(step) + 1 if step < 1000 else 11 + 14 * math.log(step / 1000, 143)


TICKS = [0, 8, 128, 1000, 3000, 10000, 30000, 143000]
AXIS = dict(tickvals=[position(t) for t in TICKS], ticktext=[f"{t // 1000}k" if t >= 1000 else str(t) for t in TICKS],
            showgrid=True, gridcolor="#eceef3", zeroline=False, title="training step")


def overview(settings, task, how):
    rows, figure = [s for s in settings if s["task"] == task], go.Figure()
    for s in rows:
        steps, p = s["frame"].step.tolist(), phases(s["frame"].step, s["frame"].score, how)
        cuts = [0, p["onset"], p["saturation"], len(steps) - 1] if p["lengths"] else [0, len(steps) - 1]
        for name, a, b in zip(("before", "learning", "after") if p["lengths"] else ("none",), cuts, cuts[1:]):
            text = f"{s['model']} · {p['kind']}<br>{name if name != 'none' else 'no phases'}: {steps[a]:,} to {steps[b]:,}"
            figure.add_bar(y=[s["model"]], x=[position(steps[b]) - position(steps[a])], base=[position(steps[a])],
                           orientation="h", marker=dict(color=COLORS[name], line=dict(color="white", width=1)),
                           hovertemplate=text + "<extra></extra>", showlegend=False, customdata=[s["model"]])
    figure.update_layout(barmode="overlay", height=70 + 30 * len(rows), margin=dict(l=100, r=20, t=10, b=45), font=FONT,
                         plot_bgcolor="white", xaxis=AXIS, yaxis=dict(autorange="reversed"))
    return figure


def curve(setting, how):
    frame = setting["frame"]
    p, x, figure = phases(frame.step, frame.score, how), [position(s) for s in frame.step], go.Figure()
    if p["lengths"]:
        cuts = [0, p["onset"], p["saturation"], len(x) - 1]
        for name, a, b in zip(("before", "learning", "after"), cuts, cuts[1:]):
            figure.add_vrect(x0=x[a], x1=x[b], fillcolor=COLORS[name], opacity=.13, line_width=0)
        for share in (.1, .9):
            figure.add_hline(y=p["start"] + share * p["gain"], line=dict(color="#5c5f6b", dash="dot", width=1))
    figure.add_scatter(x=x, y=frame.score, name="P(correct)", line=dict(color="#b9bcc8", width=1.5), customdata=frame.step,
                       hovertemplate="step %{customdata:,}<br>%{y:.3f}<extra></extra>")
    figure.add_scatter(x=x, y=smooth(frame.score.to_numpy()), name="running median", line=dict(color="#14110f", width=2),
                       hoverinfo="skip")
    figure.update_layout(height=340, margin=dict(l=60, r=20, t=30, b=45), font=FONT, plot_bgcolor="white", xaxis=AXIS,
                         yaxis=dict(title="P(correct)", gridcolor="#eceef3"), legend=dict(orientation="h", y=1.12))
    return figure, p


def build(settings):
    app = Dash(__name__, title="Training phases")
    tasks = list(dict.fromkeys(s["task"] for s in settings))
    key = lambda name: html.Span([html.I(style=dict(background=COLORS[name], display="inline-block", width=14, height=14,
                                                    marginRight=6, verticalAlign="middle")), name if name != "none" else "no phases"],
                                 style=dict(marginRight=18))
    app.layout = html.Main([
        html.H1("When does each model learn the task?", style=dict(fontSize=32, margin="0 0 8px")),
        html.P("Phases come from P(correct) only: before 10% of the gain, 10% to 90%, and after. No graph metric is used."),
        html.Div([dcc.Dropdown({t: TASKS.get(t, t) for t in tasks}, tasks[0], id="task", clearable=False, style=dict(width=220)),
                  dcc.Dropdown(HOW, CROSSINGS[0], id="how", clearable=False, style=dict(width=280))],
                 style=dict(display="flex", gap=12, flexWrap="wrap", margin="12px 0")),
        html.Div([key(n) for n in COLORS]), dcc.Graph(id="overview", config=dict(displayModeBar=False)),
        html.H2(id="title", style=dict(fontSize=22)), html.P(id="note"), dcc.Graph(id="curve", config=dict(displayModeBar=False)),
        html.P("Select a bar to see that model.", style=dict(color="#5c5f6b"))],
        style=dict(maxWidth=1100, margin="auto", padding=24, fontFamily=FONT["family"], color=FONT["color"]))

    @app.callback(Output("overview", "figure"), Input("task", "value"), Input("how", "value"))
    def _overview(task, how):
        return overview(settings, task, how)

    @app.callback(Output("curve", "figure"), Output("title", "children"), Output("note", "children"),
                  Input("task", "value"), Input("how", "value"), Input("overview", "clickData"))
    def _curve(task, how, click):
        model = click["points"][0]["y"] if click else None
        rows = [s for s in settings if s["task"] == task]
        s = next((s for s in rows if s["model"] == model), rows[-1])
        figure, p = curve(s, how)
        counts = "{} checkpoints before, {} during and {} after learning.".format(*p["lengths"]) if p["lengths"] else "No phases."
        return figure, f"{TASKS.get(task, task)}, {s['model']}", f"{p['kind'].capitalize()}: {p['start']:.2f} to {p['end']:.2f}. {counts}"
    return app
