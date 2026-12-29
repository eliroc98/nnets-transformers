"""Second dashboard, written from scratch: one question per page. Page 1: the phases of each score curve."""
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from .rule import phases

COLORS = {"flat": "#b9bcc8", "rising": "#d9480f", "stable": "#1d2bd8", "none": "#e9eaf0"}
TASKS = {"induction": "Induction", "ioi": "IOI", "greater_than": "Greater-than", "sva": "SVA",
         "gendered_pronoun": "Gendered pronoun"}
FONT = dict(family="Inter, system-ui, sans-serif", size=13, color="#14110f")


def position(step):
    """Checkpoint axis: powers of two evenly spaced before 1,000, then one unit per 1,000 steps (compressed)."""
    import math
    return 0. if step == 0 else math.log2(step) + 1 if step < 1000 else 11 + 14 * math.log(step / 1000, 143)


TICKS = [0, 8, 128, 1000, 3000, 10000, 30000, 143000]
AXIS = dict(tickvals=[position(t) for t in TICKS], ticktext=[f"{t // 1000}k" if t >= 1000 else str(t) for t in TICKS],
            showgrid=True, gridcolor="#eceef3", zeroline=False, title="training step")


def cuts(p, last):
    """[(phase, first index, last index)] for drawing; one bar when the score never starts to rise."""
    if p["start"] is None:
        return [("none", 0, last)]
    if not p["lengths"]:
        return [("flat", 0, p["start"]), ("rising", p["start"], last)]
    parts = [("flat", 0, p["start"]), ("rising", p["start"], p["stable"]), ("stable", p["stable"], last)]
    return [part for part in parts if part[2] > part[1]]


def overview(settings, task):
    rows, figure = [s for s in settings if s["task"] == task], go.Figure()
    for s in rows:
        steps, p = s["frame"].step.tolist(), phases(s["frame"].step, s["frame"].score)
        for name, a, b in cuts(p, len(steps) - 1):
            text = f"{s['model']} · {p['kind']}<br>{name if name != 'none' else 'no phases'}: {steps[a]:,} to {steps[b]:,}"
            figure.add_bar(y=[s["model"]], x=[position(steps[b]) - position(steps[a])], base=[position(steps[a])],
                           orientation="h", marker=dict(color=COLORS[name], line=dict(color="white", width=1)),
                           hovertemplate=text + "<extra></extra>", showlegend=False, customdata=[s["model"]])
    figure.update_layout(barmode="overlay", height=70 + 30 * len(rows), margin=dict(l=100, r=20, t=10, b=45), font=FONT,
                         plot_bgcolor="white", xaxis=AXIS, yaxis=dict(autorange="reversed"))
    return figure


def curve(setting):
    frame = setting["frame"]
    p, x, figure = phases(frame.step, frame.score), [position(s) for s in frame.step], go.Figure()
    for name, a, b in cuts(p, len(x) - 1):
        figure.add_vrect(x0=x[a], x1=x[b], fillcolor=COLORS[name], opacity=.13, line_width=0)
    figure.add_hline(y=p["threshold"], line=dict(color="#5c5f6b", dash="dot", width=1), annotation_text="flat beginning, upper limit",
                     annotation_position="bottom right")
    figure.add_scatter(x=x, y=frame.score, name="P(correct)", line=dict(color="#14110f", width=2), customdata=frame.step,
                       hovertemplate="step %{customdata:,}<br>%{y:.3f}<extra></extra>")
    figure.update_layout(height=340, margin=dict(l=60, r=20, t=30, b=45), font=FONT, plot_bgcolor="white", xaxis=AXIS,
                         yaxis=dict(title="P(correct)", gridcolor="#eceef3"), showlegend=False)
    return figure, p


def build(settings):
    app = Dash(__name__, title="Training phases")
    tasks = list(dict.fromkeys(s["task"] for s in settings))
    key = lambda name: html.Span([html.I(style=dict(background=COLORS[name], display="inline-block", width=14, height=14,
                                                    marginRight=6, verticalAlign="middle")), name if name != "none" else "no phases"],
                                 style=dict(marginRight=18))
    app.layout = html.Main([
        html.H1("When does each model learn the task?", style=dict(fontSize=32, margin="0 0 8px")),
        html.P("Learning starts when P(correct) rises significantly above its flat beginning; dips are allowed. It ends when "
               "the score no longer changes significantly. No graph metric is used."),
        html.Div([dcc.Dropdown({t: TASKS.get(t, t) for t in tasks}, tasks[0], id="task", clearable=False, style=dict(width=220))],
                 style=dict(display="flex", gap=12, flexWrap="wrap", margin="12px 0")),
        html.Div([key(n) for n in COLORS]), dcc.Graph(id="overview", config=dict(displayModeBar=False)),
        html.H2(id="title", style=dict(fontSize=22)), html.P(id="note"), dcc.Graph(id="curve", config=dict(displayModeBar=False)),
        html.P("Select a bar to see that model.", style=dict(color="#5c5f6b"))],
        style=dict(maxWidth=1100, margin="auto", padding=24, fontFamily=FONT["family"], color=FONT["color"]))

    @app.callback(Output("overview", "figure"), Input("task", "value"))
    def _overview(task):
        return overview(settings, task)

    @app.callback(Output("curve", "figure"), Output("title", "children"), Output("note", "children"),
                  Input("task", "value"), Input("overview", "clickData"))
    def _curve(task, click):
        model = click["points"][0]["y"] if click else None
        rows = [s for s in settings if s["task"] == task]
        s = next((s for s in rows if s["model"] == model), rows[-1])
        figure, p = curve(s)
        note = f"{p['kind'].capitalize()}."
        if p["start"] is not None:
            note += (f" Starts at step {int(s['frame'].step[p['start']]):,}; the median rises from {p['baseline']:.3f} to "
                     f"{p['median_after']:.3f} (threshold {p['threshold']:.3f}).")
        if p["lengths"]:
            note += " Checkpoints: {} flat, {} rising, {} stable.".format(*p["lengths"])
        return figure, f"{TASKS.get(task, task)}, {s['model']}", note
    return app
