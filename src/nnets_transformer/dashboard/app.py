"""Dash application factory. Nothing is loaded at import time; data access is CPU-only.

Shared selection (export, trajectory, threshold, metric, checkpoint, pinned
components) drives every view. Display limits apply to the browser view only.
"""
import base64
import functools
import json
import re
import threading
import time
import traceback

import dash
from dash import Input, Output, State, ctx, dash_table, dcc, html, no_update
import dash_cytoscape as cyto
import pandas as pd

from . import figures
from . import fitcache
from . import rq
from .exports import chart_html, provenance, table_bytes
from .help import HELP_TEXT
from .state import ViewState, metric_options, reconcile
from .status import attempts, tail

TABS = ("overview", "components", "roles", "compare", "network", "status",
        "rq_topo_hub", "rq1_topology", "rq2_hubs", "rq3_phases")


def _help(key):
    """Native disclosure with the Method / How it works / How to read copy for an analysis."""
    text = HELP_TEXT[key]
    body = "\n\n".join(f"**{label}** — {text[field]}" for label, field in
                       (("Method", "method"), ("How it works", "how"), ("How to read it", "read")))
    return html.Details([html.Summary("ⓘ method & how to read"),
                         dcc.Markdown(body, className="help-note")], className="rq-help")


def _panel(key, title, *children, question=None):
    """Collapsible section: only the title shows until opened (assets/panels.js keeps it open
    across tab switches). Contents stay mounted, so callbacks update closed panels too.

    `question` renders a muted one-line subtitle under the title stating what the plot answers."""
    summary = title if question is None else [html.Div(title), html.Div(question, className="panel-question")]
    return html.Details([html.Summary(summary), html.Div(list(children), className="panel-body")],
                        id=f"panel-{key}", className="plot-panel")


def _options(values, label=str):
    return [{"label": label(v), "value": v} for v in values]


def _trajectory_label(row):
    parts = [row.get("model_id"), row.get("task"), row.get("replacement_condition") or row.get("replacement"), row.get("graph_version"),
             row.get("resolution"), row.get("dtype"), row.get("training_seed")]
    return " · ".join(str(p) for p in parts if p is not None and p == p) + f" [{row['checkpoints']} ckpts]"


# Top-level selectors (choose which export to open); each export is one model x one task.
TASK_ORDER = ("induction", "ioi", "greater_than", "sva", "gendered_pronoun")


def _short_model(model):
    return str(model).split("/")[-1]


def _model_sort_key(model):
    """Order Pythia-style ids by parameter count (14m < 1.4b < 12b), not lexically."""
    short = _short_model(model).lower()
    match = re.search(r"([\d.]+)\s*([mb])", short)
    if not match:
        return (1, 0.0, short)
    value = float(match.group(1)) * (1000 if match.group(2) == "b" else 1)
    return (0, value, short)


def _task_sort_key(task):
    task = str(task)
    return (TASK_ORDER.index(task) if task in TASK_ORDER else len(TASK_ORDER), task)


def cascade_select(frame, keys, id_col, chosen, preferred=None, sort_keys=None):
    """Valid options per selector level given earlier choices; resolve to one id_col value.

    Keeps each choice if still valid under the earlier ones, else falls back to the first
    option. If `preferred` names an existing id, its own key values take precedence.
    """
    sort_keys = sort_keys or {}
    if preferred is not None and preferred in set(frame[id_col]):
        row = frame[frame[id_col] == preferred].iloc[0]
        chosen = [row[k] for k in keys]
    chosen = list(chosen) + [None] * (len(keys) - len(chosen))
    subset, options, values = frame, [], []
    for key, value in zip(keys, chosen):
        available = sorted(subset[key].unique(), key=sort_keys.get(key))
        value = value if value in available else (available[0] if available else None)
        options.append(available)
        values.append(value)
        subset = subset[subset[key] == value]
    resolved = subset[id_col].iloc[0] if len(subset) else None
    return options, values, resolved


# Within-export trajectory selectors: an export fixes model+task, so only these vary.
LEVELS = (("traj-replacement", "replacement", "Replacement"), ("traj-graph", "graph", "Graph"))


def trajectory_levels(frame):
    """One row per trajectory with the four selector keys (model, task, replacement, graph)."""
    rows = []
    for r in frame.to_dict("records"):
        model = str(r.get("model_id"))
        extras = [str(v) for k, v in (("training_seed", r.get("training_seed")), ("dtype", r.get("dtype")))
                  if v is not None and v == v and v not in {"standard-release", "float32"}]
        rows.append({"trajectory_id": r["trajectory_id"], "checkpoints": r.get("checkpoints"),
                     "model": " · ".join([model, *extras]), "task": str(r.get("task")),
                     "replacement": str(r.get("replacement_condition") or r.get("replacement")),
                     "graph": f"{r.get('graph_version')} · {r.get('resolution')}"})
    return pd.DataFrame(rows, columns=["trajectory_id", "checkpoints", "model", "task", "replacement", "graph"])


# Preferred default for each trajectory level when nothing is chosen yet. The global-valid-position
# mean ablation is the intended default; the donor/*/matched conditions are degenerate (empty graphs).
LEVEL_DEFAULTS = {"replacement": "mean/noising/global-valid-position-mean-v1"}


def cascade(levels, chosen, preferred=None, defaults=None):
    """Valid options per level given earlier choices; keep a choice if still valid, else a
    preferred default (when supplied and available), else the first option."""
    defaults = defaults or {}
    if preferred is not None and preferred in set(levels.trajectory_id):
        row = levels[levels.trajectory_id == preferred].iloc[0]
        chosen = [row[key] for _, key, _ in LEVELS]
    subset, options, values = levels, [], []
    for (_, key, _), value in zip(LEVELS, chosen):
        available = sorted(subset[key].unique())
        if value not in available:
            fallback = defaults.get(key)
            value = fallback if fallback in available else (available[0] if available else None)
        options.append(available)
        values.append(value)
        subset = subset[subset[key] == value]
    return options, values, (subset.trajectory_id.iloc[0] if len(subset) else None), len(subset)


THEME_STORAGE_KEY = "nnets-dashboard-theme"


def network_stylesheet(dark=False):
    """Cytoscape draws on a canvas, so page CSS can't reach it: labels/edges need theme colours here."""
    palette = figures.PALETTE_DARK if dark else figures.PALETTE
    ink, paper = ("#e9e4d9", "#1b1915") if dark else ("#201c17", "#faf8f4")
    edge = "#6f685b" if dark else "#a69d8e"
    removed, added = ("#e0625f", "#6cc070") if dark else ("#d62728", "#2ca02c")
    return [{"selector": "node", "style": {"label": "data(label)", "width": "data(size)", "height": "data(size)",
                                           "font-size": "8px", "color": ink, "text-outline-color": paper,
                                           "text-outline-width": 1.5, "background-color": palette[0]}},
            {"selector": "edge", "style": {"width": "data(width)", "curve-style": "bezier", "target-arrow-shape": "triangle",
                                           "line-color": edge, "target-arrow-color": edge, "opacity": .6}},
            {"selector": ".only_a", "style": {"line-color": removed, "target-arrow-color": removed}},
            {"selector": ".only_b", "style": {"line-color": added, "target-arrow-color": added}},
            {"selector": ".selected", "style": {"background-color": palette[1]}}]


SCORE_OPTIONS = [{"label": "P(correct) ↑", "value": "normp"},
                 {"label": "accuracy ↑", "value": "accuracy"},
                 {"label": "margin (logit, overshoots)", "value": "margin"}]


def create_app(repository, config, job=None):
    app = dash.Dash(__name__, title="nnets-transformer training dashboard", suppress_callback_exceptions=True)
    app.repository = repository
    timings = app.timings = {}

    heavy = threading.RLock()

    def shared(maxsize):
        """lru_cache for results read from every setting, computed one at a time: requests are served in
        parallel, and callbacks that need the same grid at once must wait for it instead of repeating it."""
        def wrap(function):
            cached = functools.lru_cache(maxsize=maxsize)(function)

            @functools.wraps(function)
            def inner(*args):
                with heavy:
                    return cached(*args)
            return inner
        return wrap

    def logged(name):
        def wrap(function):
            @functools.wraps(function)
            def inner(*args, **kwargs):
                started = time.perf_counter()
                try:
                    return figures.fit_all_titles(function(*args, **kwargs))
                except dash.exceptions.PreventUpdate:
                    raise
                except Exception as exc:
                    if job is not None:
                        job.event("callback_error", severity="ERROR", callback=name, message=str(exc),
                                  traceback=traceback.format_exc())
                    raise
                finally:
                    timings.setdefault(name, []).append(time.perf_counter()-started)
                    del timings[name][:-200]
            return inner
        return wrap

    def current(export_id, trajectory_id, threshold, metric, step_index, pinned=None, axis="step", log_x=None, quantile=.95):
        state = ViewState(export_id=export_id, trajectory_id=trajectory_id, threshold=threshold, metric=metric,
                          pinned=pinned or [], axis=axis or "step", log_x=bool(log_x and "log" in log_x), quantile=quantile or .95)
        if export_id and trajectory_id:
            steps = repository.steps(export_id, trajectory_id)
            if step_index is not None and 0 <= step_index < len(steps):
                state.step = steps[step_index]
        return state

    tab_colors = {"border": "#d3cbba", "primary": "#3d5a80", "background": "transparent"}
    app.layout = html.Div([
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="requested-view"),
        dcc.Download(id="download"),
        html.Header([html.H3("Component-influence graphs over training"),
                     html.P("Influence-graph trajectories across training checkpoints", className="subtitle")],
                    className="masthead"),
        html.Div([
            html.Div([html.Label("Collection"), dcc.Dropdown(id="collection", clearable=False, style={"width": "170px"})], className="field"),
            html.Div([html.Label("Model"), dcc.Dropdown(id="model", clearable=False, style={"width": "150px"})], className="field"),
            html.Div([html.Label("Task"), dcc.Dropdown(id="task", clearable=False, style={"width": "170px"})], className="field"),
            dcc.Dropdown(id="export", clearable=False, style={"display": "none"}),  # resolved export id (collection+model+task)
            *[html.Div([html.Label(label), dcc.Dropdown(id=component, clearable=False, style={"width": width})], className="field")
              for (component, _, label), width in zip(LEVELS, ("340px", "190px"))],
            dcc.Store(id="trajectory"),
            html.Div([html.Label("Threshold"), dcc.Dropdown(id="threshold", clearable=False, style={"width": "110px"})], className="field"),
            html.Div([html.Label("Component metric"), dcc.Dropdown(id="metric", clearable=False, style={"width": "170px"})], className="field"),
            html.Div([html.Label("Behavioral score"), dcc.Dropdown(id="score", clearable=False,
                      options=SCORE_OPTIONS,
                      value="normp", style={"width": "190px"})],
                     className="field", title="Capability axis for the RQ time-series: bounded P(correct)/accuracy "
                     "(higher = more capable) vs the raw margin, which overshoots mid-training."),
            html.Div([html.Label("Training axis"), dcc.RadioItems(id="axis", options=[{"label": "steps", "value": "step"},
                      {"label": "tokens seen", "value": "tokens"}], value="step", inline=True),
                      dcc.Checklist(id="log-x", options=[{"label": "log x (step 0 marked)", "value": "log"}], value=["log"])], className="field"),
            html.Div([html.Label("Artifacts"), html.Button("Refresh", id="refresh"),
                      dcc.Upload(html.Button("Load saved view"), id="upload-view")], className="field"),
            html.Div([html.Label("Theme"), html.Button("🌙 Dark", id="theme-toggle", title="Switch light / dark (remembered in this browser)")], className="field"),
            dcc.Store(id="theme", data="light"),
        ], className="toolbar"),
        html.Div(id="catalog-notes", className="note note--error"),
        html.Div([html.Button("◀ previous", id="previous"), html.Button("next ▶", id="next"),
                  html.Span(id="checkpoint-label", className="ckpt-label"),
                  html.Div(dcc.Slider(id="checkpoint", min=0, max=0, step=1, value=0, marks=None,
                           tooltip={"placement": "bottom"}), style={"flex": "1 1 auto"})], className="stepper"),
        html.Div(id="provenance", className="note"),
        html.Div([html.Button("Export view (JSON)", id="export-view"), html.Button("Export overview chart (HTML)", id="export-chart"),
                  html.Button("Export ranking (CSV)", id="export-ranking"), html.Button("Export checkpoint table (Parquet)", id="export-table"),
                  html.Span("Share", className="share-label"), dcc.Input(id="share-link", readOnly=True, style={"width": "560px"})],
                 className="export-bar"),
        dcc.Tabs(id="tabs", value="overview", className="tabs", colors=tab_colors, children=[
            dcc.Tab(label="Overview", value="overview", children=[
                _panel("overview", "Graph and behavior trajectories", html.Div([
                    html.Button("ⓘ", id="toggle-details", className="info-toggle", title="Show / hide checkpoint details"),
                    html.Div(dcc.Graph(id="overview-graph"), className="plot"),
                    html.Div(id="checkpoint-summary", className="panel summary-wrap")],
                    id="overview-wrap", className="overview-wrap tab-pad"))]),
            dcc.Tab(label="Components", value="components", children=[
                html.Div([html.Label("Pinned components (click a ranking row to add)"),
                          dcc.Dropdown(id="pinned", multi=True), dcc.Checklist(id="rank-mode", options=[{"label": "show ranks", "value": "rank"}], value=[])],
                         className="tab-pad"),
                html.Div([dash_table.DataTable(id="ranking", page_size=25, sort_action="native",
                                               style_table={"overflowX": "auto"}, style_cell={"fontSize": "12px"})],
                         style={"width": "38%", "display": "inline-block", "verticalAlign": "top"}),
                html.Div([_panel("trajectories", "Component trajectories", dcc.Graph(id="trajectories")),
                          _panel("heatmap", "Component heatmap", dcc.Graph(id="heatmap"))],
                         style={"width": "60%", "display": "inline-block", "verticalAlign": "top"})]),
            dcc.Tab(label="Role dynamics", value="roles", children=[
                html.Div([html.Label("Upper-tail quantile (strictly above; ties excluded)"),
                          dcc.Slider(id="quantile", min=.5, max=.99, step=.01, value=.95, marks={.5: ".50", .9: ".90", .95: ".95", .99: ".99"})],
                         className="tab-pad", style={"width": "40%"}),
                dcc.Markdown(id="roles-help", className="help-note", children=(
                    "**Upper-tail set** — the components whose metric value is strictly above the chosen "
                    "quantile at a checkpoint (its members show on hover of each size point).  \n"
                    "**Turnover (churn)** = 1 − Jaccard(previous set, current set): the fraction of upper-tail "
                    "membership that changed since the previous checkpoint (1 = fully replaced, 0 = unchanged).  \n"
                    "**Jaccard similarity** of two sets A, B = |A ∩ B| / |A ∪ B| (1 = identical, 0 = disjoint).  \n"
                    "**Jaccard with final checkpoint** shows how early membership settles into its final shape.")),
                _panel("roles", "Upper-tail set size and turnover", dcc.Graph(id="roles-graph"),
                       html.Div(id="membership", className="note")),
                _panel("similarity", "Checkpoint similarity", dcc.Graph(id="similarity"))]),
            dcc.Tab(label="Compare runs", value="compare", children=[
                html.P("Add any run (across any export) as its own line, selected the same way as the main run. "
                       "The main run is not added automatically.", className="note tab-pad"),
                html.Div([
                    html.Div([html.Label("Collection"), dcc.Dropdown(id="cmp-collection", clearable=False, style={"width": "160px"})], className="field"),
                    html.Div([html.Label("Model"), dcc.Dropdown(id="cmp-model", clearable=False, style={"width": "150px"})], className="field"),
                    html.Div([html.Label("Task"), dcc.Dropdown(id="cmp-task", clearable=False, style={"width": "160px"})], className="field"),
                    dcc.Dropdown(id="cmp-export", clearable=False, style={"display": "none"}),
                    html.Div([html.Label("Replacement"), dcc.Dropdown(id="cmp-replacement", clearable=False, style={"width": "320px"})], className="field"),
                    html.Div([html.Label("Graph"), dcc.Dropdown(id="cmp-graph", clearable=False, style={"width": "180px"})], className="field"),
                    dcc.Store(id="cmp-trajectory"),
                    html.Div([html.Label(" "), html.Button("+ Add line", id="cmp-add", className="primary")], className="field")], className="field-row"),
                dcc.Store(id="compare-lines", data=[]),
                html.Div([html.Label("Comparison lines (deselect to remove)"), dcc.Dropdown(id="compare", multi=True),
                          html.Div(dcc.Dropdown(id="compare-column", value="density", clearable=False, style={"width": "280px"},
                                   options=_options(["num_nodes", "active_nodes", "num_edges", "density", "admissible_density"])),
                                   style={"marginTop": "8px"})], className="field", style={"display": "block", "marginTop": "10px"}),
                html.Div(id="compare-notes", className="note note--error"),
                _panel("compare", "Graph metric across runs", dcc.Graph(id="compare-graph")),
                _panel("behavior", "Behavioral scores by task", dcc.Graph(id="behavior-facets"))]),
            dcc.Tab(label="Network", value="network", children=[
                html.Div([html.Label("Minimum strength"), dcc.Input(id="min-strength", type="number", min=0, step=.01, debounce=True),
                          html.Label(" Max displayed edges"), dcc.Input(id="max-edges", type="number", min=1, value=config.get("network_max_edges", 300), debounce=True),
                          dcc.Checklist(id="neighborhood", options=[{"label": "neighborhood of selected node only", "value": "on"}], value=[], inline=True),
                          html.Label(" Difference against step"), dcc.Dropdown(id="compare-step", style={"width": "160px", "display": "inline-block"})]),
                html.Div(id="network-counts", style={"fontSize": "13px", "fontWeight": "bold", "margin": "8px 0"}),
                _panel("network", "Influence network",
                       cyto.Cytoscape(id="network", layout={"name": "preset"}, style={"width": "100%", "height": "620px"},
                                      elements=[], stylesheet=network_stylesheet(), responsive=True),
                       html.Div(id="node-details", className="note"))]),
            dcc.Tab(label="Regression", value="rq_topo_hub", children=[
                html.Div([
                    html.P("One standardized regression per (task, size) of the behavioral score on the "
                           "topology metrics, the hub turnover (elbow top-k churn) of every centrality, "
                           "AND the hub composition (elbow top-k component-type fractions) of every "
                           "centrality. Threshold, ablation and score are the global selectors above. "
                           "A predictor that never varies in a setting is excluded from the fit and "
                           "shown as × (constant); one collinear with a kept predictor (e.g. the "
                           "composition fractions sum to 1) as · (aliased).", className="note"),
                    html.Div(id="rqth-score-banner"),
                    html.Div(id="rqth-liveness", className="note"),
                    html.Div([html.Label("Prewhiten"),
                              dcc.RadioItems(id="rqth-prewhiten", inline=True, value="ar1",
                                  options=[{"label": "AR(1) residual", "value": "ar1"},
                                           {"label": "first difference", "value": "difference"},
                                           {"label": "raw levels", "value": "none"}]),
                              html.Label("Max lag (checkpoints)"),
                              dcc.Slider(id="rqth-maxlag", min=1, max=20, step=1, value=20,
                                         marks={1: "1", 5: "5", 10: "10", 15: "15", 20: "20"})],
                             className="tab-pad", style={"width": "55%"}),
                    _panel("reg-best", "Best experimental settings",
                           _help("reg_best"),
                           html.Div([html.Label("Minimum checkpoints in every fit"),
                                     dcc.RadioItems(id="reg-best-min", inline=True, value=100,
                                         options=[{"label": "no minimum", "value": 0},
                                                  *({"label": str(n), "value": n} for n in (50, 100, 130))])],
                                    className="field"),
                           dcc.Interval(id="reg-best-poll", interval=3000, disabled=True),
                           html.Div([html.Label("Layout"),
                                     dcc.RadioItems(id="reg-best-layout", inline=True, value="split",
                                         options=[{"label": "one panel per replacement", "value": "split"},
                                                  {"label": "all together", "value": "together"}])],
                                    className="field"),
                           dcc.Graph(id="reg-best-radar"),
                           html.Div(id="reg-best-note", className="note"),
                           html.Details([html.Summary("Exact values (top 10 by mean R²)"),
                                         html.Div(id="reg-best-table", className="rq-table-wrap")]),
                           question="Which replacement, threshold and score do best across tasks, robustness and checkpoint support?"),
                    _panel("rqth-table", "Regression table",
                           _help("rq1_regression"), html.Div(id="rqth-table", className="rq-table-wrap"),
                           question="Which topology/hub/composition features co-move with capability, and how strongly, per task and size?"),
                    _panel("rqth-equations", "Regression equations",
                           _help("rq1_equations"), html.Div(id="rqth-equations", className="rq-table-wrap"),
                           question="The standardized model of capability per (task, size), as a sum of feature contributions."),
                    _panel("rqth-coefs", "Coefficient sign & magnitude",
                           _help("rqth_coefficients"),
                           html.Div([html.Label("Pool over tasks and sizes, for"),
                                     dcc.RadioItems(id="rqth-coef-scope", inline=True, value="selected",
                                         options=[{"label": "selected threshold & replacement", "value": "selected"},
                                                  {"label": "all settings (every threshold × replacement)",
                                                   "value": "all"}])], className="field"),
                           dcc.Interval(id="rqth-coef-poll", interval=3000, disabled=True),
                           dcc.Graph(id="rqth-coefs"),
                           html.Div(id="rqth-coef-note", className="note"),
                           question="Across settings, is each feature's effect on capability consistently positive/negative and how large?"),
                    _panel("rqth-lag-dots", "Lead-lag timing",
                           dcc.Graph(id="rqth-lag-dots"),
                           question="Does each feature lead or lag capability (does it change before or after performance)?"),
                    _panel("reg-fit", "Fit quality (adjusted R²)",
                           dcc.Graph(id="reg-fit-quality"), html.Div(id="reg-fit-quality-note", className="note"),
                           dcc.Interval(id="reg-fit-poll", interval=3000, disabled=True),
                           dcc.Graph(id="reg-fit-factors"), html.Div(id="reg-fit-note", className="note"),
                           question="Which models, thresholds, ablations, tasks and scores have capability best explained by the fit? (all grouped by task)"),
                    _panel("reg-ev-overall", "Contribution to explained variance (overall)",
                           dcc.Graph(id="reg-ev-overall"),
                           question="Which coefficients explain the most variance in capability, pooled over all settings?"),
                    _panel("reg-ev-grid", "Contribution to explained variance (per setting)",
                           _help("reg_ev_grid"), dcc.Graph(id="reg-ev-grid"),
                           question="How is the explained variance of each experimental setting split over its significant coefficients?"),
                    _panel("reg-sig-overlap", "Overlap of significant coefficients",
                           _help("reg_sig_overlap"), dcc.Graph(id="reg-sig-overlap"),
                           html.Div(id="reg-sig-overlap-note", className="note"),
                           html.H4("Most shared sets of significant coefficients"),
                           html.Div(id="reg-shared-sets", className="rq-table-wrap"),
                           question="Are the same coefficients significant across tasks and across sizes?"),
                    _panel("reg-pairs", "Trajectory consistency across tasks and sizes",
                           _help("metric_pairs"),
                           dcc.RadioItems(id="reg-pairs-scope", inline=True, value="all",
                               options=[{"label": "all settings (aggregate)", "value": "all"},
                                        {"label": "selected setting vs its siblings", "value": "selected"}]),
                           dcc.RadioItems(id="reg-pairs-axis", inline=True, value="task",
                               options=[{"label": "across tasks (same size)", "value": "task"},
                                        {"label": "across sizes (same task)", "value": "model"}]),
                           dcc.Graph(id="reg-pairs"),
                           question="Does each metric (topology, hub turnover, hub composition) evolve the same way "
                                    "across tasks (and across sizes)?"),
                    _panel("reg-comovement", "Metric co-movement",
                           _help("metric_comovement"),
                           dcc.RadioItems(id="reg-comovement-scope", inline=True, value="selected",
                               options=[{"label": "selected setting", "value": "selected"},
                                        {"label": "all settings (aggregate)", "value": "all"}]),
                           dcc.Graph(id="reg-comovement"),
                           question="Which metrics (topology, hub turnover, hub composition) rise and fall together "
                                    "during training?")],
                    className="tab-pad")]),
            dcc.Tab(label="RQ1 · Topology", value="rq1_topology", children=[
                html.Div([
                    html.P("How the topology metrics themselves evolve over training. Threshold and ablation "
                           "are the global selectors above; the regression of behaviour on topology, the "
                           "consistency of trajectories across tasks and sizes, and the co-movement of metrics "
                           "are in the Regression tab.", className="note"),
                    html.Div(id="rq1-score-banner"),
                    html.Div(id="rq1-liveness", className="note"),
                    html.Div([html.Label("Training axis"),
                              dcc.RadioItems(id="rq1-trend-logx", inline=True, value="log",
                                  options=[{"label": "log steps", "value": "log"},
                                           {"label": "linear steps", "value": "linear"}]),
                              html.Label("Mean and median over components"),
                              dcc.RadioItems(id="rq1-trend-stats", inline=True, value="separate",
                                  options=[{"label": "separate plots", "value": "separate"},
                                           {"label": "same plot (mean solid, median dashed)", "value": "together"}])],
                             className="tab-pad", style={"width": "55%"}),
                    _panel("rq1-trends", "Topology metric trajectories",
                           dcc.Graph(id="rq1-trends"),
                           question="How does each topology metric evolve over training, and does it differ by size and task?")],
                    className="tab-pad")]),
            dcc.Tab(label="RQ2 · Hubs", value="rq2_hubs", children=[
                html.Div([
                    html.Div([html.Label("Hub-set definition"),
                              dcc.RadioItems(id="rq2-quantile", inline=True, value=rq.ELBOW_QUANTILE,
                                  options=[{"label": "q.90", "value": .90}, {"label": "q.95", "value": .95},
                                           {"label": "q.99", "value": .99},
                                           {"label": "elbow (top-k)", "value": rq.ELBOW_QUANTILE}]),
                              html.Label("Fixed k (scree comparison only)"),
                              dcc.Input(id="rq2-fixedk", type="number", min=1, step=1, value=10),
                              html.Label("Max lag (checkpoints)"),
                              dcc.Slider(id="rq2-maxlag", min=1, max=10, step=1, value=10,
                                         marks={1: "1", 5: "5", 10: "10"}),
                              html.Label("Prewhiten"),
                              dcc.RadioItems(id="rq2-prewhiten", inline=True, value="ar1",
                                  options=[{"label": "AR(1) residual", "value": "ar1"},
                                           {"label": "first difference", "value": "difference"},
                                           {"label": "raw levels", "value": "none"}])],
                             className="tab-pad", style={"width": "60%"}),
                    html.P("The hub-set definition (a quantile cut, or the parameter-free elbow top-k) "
                           "drives every RQ2 analysis. The small multiples span all six centralities; the "
                           "composition, overlap and membership plots use the globally-selected model size "
                           "and checkpoint. Fixed k is a scree comparison only.", className="note"),
                    html.Div(id="rq2-score-banner"),
                    _panel("rq2-churn", "Hub reassignment headline (late-training churn)",
                           dcc.Graph(id="rq2-churn-summary"),
                           question="Which (task, size) settings still reassign their hubs late in training?"),
                    html.Div([html.Label("Mean and median over sizes (churn and persistence plots)"),
                              dcc.RadioItems(id="rq2-trend-stats", inline=True, value="together",
                                  options=[{"label": "separate plots", "value": "separate"},
                                           {"label": "same plot (mean solid, median dashed)", "value": "together"}])],
                             className="tab-pad", style={"width": "60%"}),
                    _panel("rq2-churn-trends", "Hub churn over training",
                           dcc.Graph(id="rq2-churn-trends"),
                           question="How much does hub membership churn over training, across centralities, tasks and sizes?"),
                    _panel("rq2-persistence", "Hub-set persistence over training",
                           dcc.Graph(id="rq2-persistence"),
                           question="How stable is the upper-tail hub set from one checkpoint to the next?"),
                    _panel("rq2-scree", "Scree curves", _help("rq2_scree"), dcc.Graph(id="rq2-scree"),
                           question="Where is the hub cut-off (elbow) in the centrality distribution, and how does it vary by task and size?"),
                    _panel("rq2-composition", "Hub composition", _help("rq2_composition"), dcc.Graph(id="rq2-composition"),
                           question="What component types make up the hub set over training, across centralities and tasks?"),
                    _panel("rq2-overlap", "Hub overlap across tasks", _help("rq2_overlap"), dcc.Graph(id="rq2-overlap"),
                           question="Do different tasks rely on the same hub components, and does that depend on the centrality?"),
                    _panel("rq2-membership", "Hub membership by centrality",
                           html.Div(id="rq2-overlap-members"),
                           question="Which components are hubs under which centrality measures at this checkpoint?"),
                    _panel("rq2-turnover", "Hub turnover ↔ score: selected setting", _help("rq2_turnover"),
                           dcc.Graph(id="rq2-turnover")),
                    _panel("rq2-turnover-table", "Hub turnover ↔ score (table)",
                           html.Div(id="rq2-turnover-table", className="rq-table-wrap")),
                    _panel("rq2-turnover-equations", "Hub turnover equations", _help("rq2_turnover_equations"),
                           html.Div(id="rq2-turnover-equations", className="rq-table-wrap")),
                    _panel("rq2-turnover-crosscorr", "Hub turnover lead-lag timing",
                           html.Div(id="rq2-turnover-crosscorr")),
                    _panel("rq2-composition-table", "Hub composition ↔ score (table)", _help("rq2_composition_cc"),
                           html.Div(id="rq2-composition-table", className="rq-table-wrap")),
                    _panel("rq2-composition-equations", "Hub composition equations", _help("rq2_composition_equations"),
                           html.Div(id="rq2-composition-equations", className="rq-table-wrap")),
                    _panel("rq2-composition-crosscorr", "Hub composition lead-lag timing",
                           html.Div(id="rq2-composition-crosscorr"))], className="tab-pad")]),
            dcc.Tab(label="RQ3 · Phases", value="rq3_phases", children=[
                html.Div([
                    html.Div([html.Label("Signal (first plot)"),
                              dcc.Dropdown(id="rq3-signal", clearable=False, value="behavioral score",
                                           options=_options(list(rq.PHASE_SIGNAL_NAMES)), style={"width": "260px"}),
                              html.Label("Detection method"),
                              dcc.RadioItems(id="rq3-method", inline=True, value="pelt_rbf", options=rq.PHASE_METHODS),
                              html.Label("k / HMM states (Binseg & HMM)"),
                              dcc.Slider(id="rq3-states", min=2, max=6, step=1, value=3,
                                         marks={2: "2", 3: "3", 4: "4", 5: "5", 6: "6"})],
                             className="tab-pad", style={"width": "60%"}),
                    html.Div(id="rq3-score-banner"),
                    _panel("rq3-universal", "Universal cut: consensus phases across all signals",
                           dcc.Graph(id="rq3-universal-cut"), html.Div(id="rq3-trend-matrix", className="rq-table-wrap")),
                    _panel("rq3-phase", "Phases of the selected signal", _help("rq3_changepoints"), dcc.Graph(id="rq3-phase")),
                    _panel("rq3-grid", "Phases of every signal, per task", _help("rq3_grid"), html.Div(id="rq3-grid")),
                    _panel("rq3-joint", "Joint phases, per task", _help("rq3_joint"), html.Div(id="rq3-joint-grid"))], className="tab-pad")]),
            dcc.Tab(label="Run status / logs", value="status", children=[
                dcc.Interval(id="status-interval", interval=int(config.get("status_refresh_seconds", 15)*1000)),
                html.Div(dash_table.DataTable(id="status-table", row_selectable="single", page_size=15, style_cell={"fontSize": "12px", "textAlign": "left"},
                                     columns=[{"name": c, "id": c} for c in ("job_id", "attempt_id", "state", "phase", "liveness", "counters", "updated_at", "last_progress_at", "exit_code")]),
                         className="tab-pad"),
                dcc.Dropdown(id="severity", options=_options(["INFO", "WARNING", "ERROR"]), placeholder="severity filter", style={"width": "200px", "margin": "10px 0"}),
                html.Pre(id="log-tail", className="logtail")]),
        ]),
    ], id="page", className="page")

    # -- requested view (URL or uploaded JSON) -------------------------------
    @app.callback(Output("requested-view", "data"), Input("url", "search"), Input("upload-view", "contents"))
    @logged("requested_view")
    def requested(search, uploaded):
        try:
            if ctx.triggered_id == "upload-view" and uploaded:
                state = ViewState.from_json(base64.b64decode(uploaded.split(",", 1)[1]).decode())
                source = "saved view"
            else:
                state = ViewState.from_query(search)
                source = "URL"
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return {"error": f"Could not read requested view: {exc}"}
        return {"state": json.loads(state.to_json())["state"], "source": source}

    def requested_state(data):
        if not data or "state" not in data:
            return ViewState()
        return ViewState.from_dict({"state": data["state"]})

    @app.callback(Output("collection", "options"), Output("collection", "value"),
                  Output("model", "options"), Output("model", "value"),
                  Output("task", "options"), Output("task", "value"),
                  Output("export", "options"), Output("export", "value"), Output("catalog-notes", "children"),
                  Input("requested-view", "data"), Input("refresh", "n_clicks"),
                  Input("collection", "value"), Input("model", "value"), Input("task", "value"), State("export", "value"))
    @logged("catalog")
    def select_export(data, _refresh, collection, model, task, export_value):
        if ctx.triggered_id == "refresh":
            repository.refresh()
            if job is not None:
                job.event("artifacts_refreshed", exports=len(repository.catalog))
        notes = [] if not data or "error" not in data else [data["error"]]
        frame = repository.exports_frame()
        if frame.empty:
            notes += ["No completed normalized exports were found."]
            notes += [f"Skipped {p['path']}: {p['problem']}" for p in repository.problems]
            return [], None, [], None, [], None, [], None, "\n".join(n for n in notes if n)
        # On a view/URL load (or refresh), honour the requested export; otherwise follow the dropdowns.
        preferred = None
        if ctx.triggered_id in (None, "refresh", "requested-view"):
            state = requested_state(data)
            if ctx.triggered_id == "refresh" and export_value:
                state.export_id = export_value
            if state.export_id is not None:
                state, reconciled = reconcile(state, repository)
                preferred = state.export_id
                notes += reconciled
        sort_keys = {"model": _model_sort_key, "task": _task_sort_key}
        options, values, export_id = cascade_select(frame, ["collection", "model", "task"], "export_id",
                                                     [collection, model, task], preferred, sort_keys)
        notes += [f"Skipped {p['path']}: {p['problem']}" for p in repository.problems]
        labels = (str, _short_model, str)
        rendered = [_options(available, label) for available, label in zip(options, labels)]
        export_options = [{"label": e, "value": e} for e in frame.export_id]
        return (rendered[0], values[0], rendered[1], values[1], rendered[2], values[2],
                export_options, export_id, "\n".join(n for n in notes if n))

    @app.callback(*[Output(component, prop) for component, _, _ in LEVELS for prop in ("options", "value")],
                  Output("trajectory", "data"), Input("export", "value"),
                  *[Input(component, "value") for component, _, _ in LEVELS], State("requested-view", "data"))
    @logged("trajectories")
    def trajectories(export_id, *values_and_view):
        *chosen, data = values_and_view
        if not export_id:
            return [*([], None)*len(LEVELS), None]
        levels = trajectory_levels(repository.trajectories(export_id))
        preferred = None
        if ctx.triggered_id in (None, "export"):
            state = requested_state(data)
            preferred = state.trajectory_id
        options, values, trajectory_id, _ = cascade(levels, chosen, preferred, LEVEL_DEFAULTS)
        result = []
        for available, value in zip(options, values):
            result += [_options(available), value]
        return [*result, trajectory_id]

    @app.callback(Output("threshold", "options"), Output("threshold", "value"), Output("metric", "options"), Output("metric", "value"),
                  Input("trajectory", "data"), Input("requested-view", "data"), State("export", "value"))
    @logged("metric_options")
    def plot_selectors(trajectory_id, data, export_id):
        if not export_id or not trajectory_id:
            return [], None, [], None
        state = requested_state(data)
        state.export_id, state.trajectory_id = export_id, trajectory_id
        thresholds, metrics = metric_options(state, repository, [])
        return _options(thresholds), state.threshold, _options(metrics), state.metric

    @app.callback(Output("checkpoint", "max"), Output("checkpoint", "marks"), Output("pinned", "options"),
                  Output("compare-step", "options"), Output("axis", "value"), Output("log-x", "value"),
                  Output("provenance", "children"),
                  Input("trajectory", "data"), State("export", "value"), State("requested-view", "data"))
    @logged("trajectory_controls")
    def controls(trajectory_id, export_id, data):
        if not export_id or not trajectory_id:
            return 0, {}, [], [], "step", ["log"], ""
        state = requested_state(data)
        state.export_id, state.trajectory_id = export_id, trajectory_id
        state, _ = reconcile(state, repository)
        steps = repository.steps(export_id, trajectory_id)
        marks = {i: str(s) for i, s in enumerate(steps) if len(steps) <= 16 or i % max(1, len(steps)//12) == 0 or i == len(steps)-1}
        components = repository.choices(export_id, "components", trajectory_id, "component")
        entry = repository.entry(export_id)
        rows = repository.select(export_id, "checkpoints", trajectory_id)
        info = [f"Export {entry['name']} · manifest {entry['manifest_sha256'][:12]} · graph {entry['manifest'].get('graph', {}).get('version')}"
                f" · scoring {rows.scoring_version.iloc[0]} · measurement {rows.measurement_status.iloc[0]}"
                f" (coverage {rows.measurement_coverage.iloc[0]})"]
        pieces = repository.pieces(export_id, trajectory_id)
        if len(pieces) > 1:
            info += [f"{len(steps)} checkpoints joined from {len(pieces)} recorded pieces: same evaluation data and "
                     "conditions, different tokenizer files. Churn and HMM regimes are recomputed over the joined run."]
        info += [f"Limitation: {l}" for l in entry["limitations"]]
        if excluded := repository.excluded_steps(export_id):
            info.append(f"Left out (degraded weights): steps {', '.join(f'{s:,}' for s in excluded)}")
        return (max(0, len(steps)-1), marks, _options(components), _options(steps),
                state.axis, ["log"] if state.log_x else [], "\n".join(info))

    @app.callback(Output("checkpoint", "value"), Input("overview-graph", "clickData"), Input("previous", "n_clicks"),
                  Input("next", "n_clicks"), Input("checkpoint", "max"), State("checkpoint", "value"),
                  State("trajectory", "data"), State("export", "value"), State("requested-view", "data"))
    @logged("checkpoint_selection")
    def select_checkpoint(click, _previous, _next, maximum, value, trajectory_id, export_id, data):
        if not export_id or not trajectory_id:
            return 0
        steps = repository.steps(export_id, trajectory_id)
        value = value or 0
        if ctx.triggered_id == "previous":
            return max(0, value-1)
        if ctx.triggered_id == "next":
            return min(len(steps)-1, value+1)
        if ctx.triggered_id == "overview-graph" and click:
            step = int(click["points"][0]["customdata"][0])
            return steps.index(step) if step in steps else no_update
        state = requested_state(data)
        state.export_id, state.trajectory_id = export_id, trajectory_id
        state, _ = reconcile(state, repository)
        return steps.index(state.step) if state.step in steps else len(steps)-1

    @app.callback(Output("pinned", "value"), Input("ranking", "active_cell"), Input("trajectory", "data"),
                  State("ranking", "data"), State("pinned", "value"), State("export", "value"), State("requested-view", "data"))
    @logged("pinning")
    def pin(cell, trajectory_id, rows, pinned, export_id, data):
        if ctx.triggered_id == "ranking" and cell and rows:
            component = rows[cell["row"]]["component"]
            return list(dict.fromkeys([*(pinned or []), component]))
        state = requested_state(data)
        state.export_id, state.trajectory_id = export_id, trajectory_id
        if not export_id or not trajectory_id:
            return []
        state, _ = reconcile(state, repository)
        return state.pinned

    selection = [Input("export", "value"), Input("trajectory", "data"), Input("threshold", "value"), Input("metric", "value"),
                 Input("checkpoint", "value")]

    def ready(*values):
        if any(v is None for v in values):
            raise dash.exceptions.PreventUpdate

    @app.callback(Output("overview-wrap", "className"), Output("toggle-details", "className"),
                  Input("toggle-details", "n_clicks"))
    @logged("toggle_details")
    def toggle_details(clicks):
        shown = bool((clicks or 0) % 2)
        return ("overview-wrap tab-pad details-open" if shown else "overview-wrap tab-pad",
                "info-toggle active" if shown else "info-toggle")

    # Theme is resolved in the browser: first visit follows the OS preference, a click flips it and the
    # choice is kept in localStorage. <html> gets the class too, so the canvas outside .page (overscroll,
    # scrollbars, native controls) matches. The store only changes when the theme does, so figures
    # aren't rebuilt needlessly on load.
    app.clientside_callback(
        """
        function(clicks, current) {
            const key = %s;
            let theme = null;
            try { theme = window.localStorage.getItem(key); } catch (e) {}
            if (clicks) {
                theme = current === "dark" ? "light" : "dark";
                try { window.localStorage.setItem(key, theme); } catch (e) {}
            } else if (theme !== "dark" && theme !== "light") {
                const query = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)");
                theme = query && query.matches ? "dark" : "light";
            }
            const dark = theme === "dark";
            document.documentElement.classList.toggle("theme-dark", dark);
            return [dark ? "page theme-dark" : "page",
                    theme === current ? window.dash_clientside.no_update : theme,
                    dark ? "☀ Light" : "🌙 Dark"];
        }
        """ % json.dumps(THEME_STORAGE_KEY),
        Output("page", "className"), Output("theme", "data"), Output("theme-toggle", "children"),
        Input("theme-toggle", "n_clicks"), State("theme", "data"))

    @app.callback(Output("network", "stylesheet"), Input("theme", "data"))
    @logged("network_theme")
    def network_theme(theme):
        return network_stylesheet(theme == "dark")

    @app.callback(Output("overview-graph", "figure"), Output("checkpoint-summary", "children"), Output("checkpoint-label", "children"),
                  *selection, Input("axis", "value"), Input("log-x", "value"), Input("theme", "data"))
    @logged("overview")
    def overview(export_id, trajectory_id, threshold, metric, index, axis, log_x, theme):
        ready(export_id, trajectory_id, threshold)
        state = current(export_id, trajectory_id, threshold, metric, index, axis=axis, log_x=log_x)
        rows = repository.select(export_id, "checkpoints", trajectory_id, threshold=threshold)
        units = repository.choices(export_id, "behavior", trajectory_id, "units")
        label = f"Clean behavioral score ({units[0]})" if units else "Clean behavioral score"
        # Component metrics are per-component: aggregate each into median/mean/IQR across components.
        # Bounded, sequential reads (one metric at a time, aggregate-and-free) keep the memory floor low.
        axis_cols = rows[["step", "tokens_seen"]].drop_duplicates() if "tokens_seen" in rows else rows[["step"]].drop_duplicates()
        summaries = {}
        for m in repository.metrics(export_id, trajectory_id):
            comp = repository.select(export_id, "components", trajectory_id, threshold=threshold, metric=m,
                                     columns=["step", "value"])
            if comp.empty:
                continue
            agg = comp.groupby("step").value.agg(q25=lambda s: s.quantile(.25), median="median",
                                                 mean="mean", sd="std", q75=lambda s: s.quantile(.75)).reset_index()
            summaries[m] = agg.merge(axis_cols, on="step", how="left")
            del comp, agg
        try:
            figure = figures.overview(rows, threshold, summaries, state.axis, state.log_x, state.step, behavior_label=label)
        except ValueError as exc:
            figure = figures.empty("Training overview", str(exc))
        if theme == "dark":
            figures.apply_dark(figure)
        summary = figures.checkpoint_summary(rows, threshold)
        row = summary[summary.step == state.step]
        pairs = [] if row.empty else [(k, v) for k, v in row.iloc[0].items()
                                      if k not in {"run_id", "trajectory_id", "dataset_sha256"}]
        details = [html.Dl([child for k, v in pairs for child in (html.Dt(str(k)), html.Dd(str(v)))], className="summary")]
        steps = repository.steps(export_id, trajectory_id)
        position = f"checkpoint {steps.index(state.step)+1}/{len(steps)}" if state.step in steps else ""
        return figure, [html.P(f"Step {state.step}", className="summary-title")] + details, f"Selected: step {state.step} ({position})"

    @app.callback(Output("ranking", "data"), Output("ranking", "columns"), Output("trajectories", "figure"), Output("heatmap", "figure"),
                  *selection, Input("pinned", "value"), Input("rank-mode", "value"), Input("axis", "value"), Input("log-x", "value"),
                  Input("theme", "data"), Input("tabs", "value"))
    @logged("components")
    def components_view(export_id, trajectory_id, threshold, metric, index, pinned, rank_mode, axis, log_x, theme, active_tab):
        if active_tab != "components":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold, metric)
        state = current(export_id, trajectory_id, threshold, metric, index, pinned, axis, log_x)
        rows = repository.select(export_id, "components", trajectory_id, threshold=threshold, metric=metric,
                                 columns=["component", "layer", "head", "value", "units", "step", "metric"]
                                 + (["tokens_seen"] if state.axis == "tokens" else []))
        table = figures.ranking(rows, state.step, metric, top=None)
        columns = [{"name": c, "id": c} for c in table.columns]
        try:
            trajectories = figures.component_trajectories(rows, metric, state.pinned, state.axis, state.log_x, bool(rank_mode))
        except ValueError as exc:
            trajectories = figures.empty(f"Pinned component trajectories — {metric}", str(exc))
        heatmap = figures.heatmap(rows, metric)
        if theme == "dark":
            figures.apply_dark(trajectories), figures.apply_dark(heatmap)
        return table.to_dict("records"), columns, trajectories, heatmap

    @functools.lru_cache(maxsize=int(config.get("cache_entries", 32)))
    def role_rows(export_id, manifest_sha, trajectory_id, threshold, quantile, metric):
        """Export roles at their saved quantile; other quantiles use the shared role definition."""
        entry = repository.entry(export_id)
        saved = (entry["manifest"].get("roles") or {}).get("quantile")
        if saved is not None and abs(saved-quantile) < 1e-12:
            return repository.select(export_id, "roles", trajectory_id, threshold=threshold, metric=metric)
        from nnets_transformer.analysis.longitudinal import role_dynamics
        rows = repository.select(export_id, "components", trajectory_id, threshold=threshold, metric=metric).copy()
        rows["run_id"] = rows.trajectory_id
        return role_dynamics(rows, quantile)

    @app.callback(Output("roles-graph", "figure"), Output("membership", "children"), Output("similarity", "figure"),
                  *selection, Input("quantile", "value"), Input("log-x", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("roles")
    def roles(export_id, trajectory_id, threshold, metric, index, quantile, log_x, theme, active_tab):
        if active_tab != "roles":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold, metric)
        state = current(export_id, trajectory_id, threshold, metric, index, log_x=log_x, quantile=quantile)
        rows = role_rows(export_id, repository.entry(export_id)["manifest_sha256"], trajectory_id, threshold, float(quantile), metric)
        change = figures.membership_change(rows, metric, state.step)
        text = (f"Step {state.step} vs {change['previous_step']} (quantile {quantile}, strictly above; ties excluded)\n"
                f"Entering: {', '.join(change['entering']) or '—'}\nLeaving: {', '.join(change['leaving']) or '—'}\n"
                f"Retained: {', '.join(change['retained']) or '—'}")
        components = repository.select(export_id, "components", trajectory_id, threshold=threshold, metric=metric,
                                       columns=["component", "step", "metric", "value"])
        roles_fig = figures.roles(rows, metric, log_x=state.log_x)
        similarity = figures.similarity_matrix(components, metric, float(quantile))
        if theme == "dark":
            figures.apply_dark(roles_fig), figures.apply_dark(similarity)
        return roles_fig, text, similarity

    # -- compare: add any run (across any export) selected the same way as the main run ----
    @app.callback(Output("cmp-collection", "options"), Output("cmp-collection", "value"),
                  Output("cmp-model", "options"), Output("cmp-model", "value"),
                  Output("cmp-task", "options"), Output("cmp-task", "value"), Output("cmp-export", "value"),
                  Input("cmp-collection", "value"), Input("cmp-model", "value"), Input("cmp-task", "value"),
                  Input("refresh", "n_clicks"))
    @logged("compare_export")
    def compare_export(collection, model, task, _refresh):
        frame = repository.exports_frame()
        if frame.empty:
            return [], None, [], None, [], None, None
        sort_keys = {"model": _model_sort_key, "task": _task_sort_key}
        options, values, export_id = cascade_select(frame, ["collection", "model", "task"], "export_id",
                                                     [collection, model, task], None, sort_keys)
        labels = (str, _short_model, str)
        rendered = [_options(available, label) for available, label in zip(options, labels)]
        return rendered[0], values[0], rendered[1], values[1], rendered[2], values[2], export_id

    @app.callback(*[Output(f"cmp-{key}", prop) for _, key, _ in LEVELS for prop in ("options", "value")],
                  Output("cmp-trajectory", "data"), Input("cmp-export", "value"),
                  *[Input(f"cmp-{key}", "value") for _, key, _ in LEVELS])
    @logged("compare_trajectory")
    def compare_trajectory(export_id, *chosen):
        if not export_id:
            return [*([], None)*len(LEVELS), None]
        levels = trajectory_levels(repository.trajectories(export_id))
        options, values, trajectory_id, _ = cascade(levels, chosen, None)
        result = []
        for available, value in zip(options, values):
            result += [_options(available), value]
        return [*result, trajectory_id]

    @app.callback(Output("compare-lines", "data"), Output("compare", "options"), Output("compare", "value"),
                  Input("cmp-add", "n_clicks"), State("cmp-export", "value"), State("cmp-trajectory", "data"),
                  State("compare-lines", "data"), State("compare", "value"), prevent_initial_call=True)
    @logged("compare_add")
    def compare_add(_clicks, export_id, trajectory_id, lines, selected):
        if not export_id or not trajectory_id:
            raise dash.exceptions.PreventUpdate
        value = f"{export_id}|{trajectory_id}"
        row = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id].to_dict()
        row["trajectory_id"] = trajectory_id
        label = f"{repository.entry(export_id)['name']} · {_trajectory_label(row)}"
        lines = [l for l in (lines or []) if l["value"] != value] + [{"label": label, "value": value}]
        options = [{"label": l["label"], "value": l["value"]} for l in lines]
        chosen = list(dict.fromkeys([*(selected or []), value]))
        return lines, options, chosen

    @app.callback(Output("compare-graph", "figure"), Output("behavior-facets", "figure"), Output("compare-notes", "children"),
                  Input("compare", "value"), Input("compare-column", "value"), Input("axis", "value"),
                  Input("log-x", "value"), Input("threshold", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("compare")
    def compare(lines, column, axis, log_x, threshold, theme, active_tab):
        if active_tab != "compare":
            raise dash.exceptions.PreventUpdate
        ready(threshold)
        series, notes, behavior = {}, [], {}
        for value in lines or []:
            export_id, _, trajectory = value.partition("|")
            if not export_id or not trajectory:
                continue
            meta = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory]
            rows = repository.select(export_id, "checkpoints", trajectory)
            rows = rows[rows.threshold == threshold].sort_values("step")
            name = f"{meta.get('model_id')} · {meta.get('task')} · {meta.get('replacement_condition') or meta.get('replacement')} (thr {threshold})"
            if rows.empty:
                notes.append(f"Not plotted — {name}: no checkpoints at this threshold.")
                continue
            try:
                figures.training_axis(rows, axis or "step")
            except ValueError as exc:
                notes.append(f"Not plotted — {name}: {exc}.")
                continue
            if column not in rows or rows[column].isna().all():
                notes.append(f"No {column} recorded for {name}.")
            series[name] = rows
            units = repository.choices(export_id, "behavior", trajectory, "units")
            behavior.setdefault(meta.get("task"), (units[0] if units else "score units", {}))[1][name] = rows
        log = bool(log_x and "log" in log_x)
        overlay = figures.compare(series, column, axis or "step", log)
        facets = figures.behavior_facets(behavior, axis or "step", log,
                                         {name: figures._line_color(i) for i, name in enumerate(series)})
        if theme == "dark":
            figures.apply_dark(overlay), figures.apply_dark(facets)
        if series:
            notes.append("Component/head identities are linked within one run only; trajectories are aligned by training axis, not by component.")
        return overlay, facets, "\n".join(notes)

    @app.callback(Output("network", "elements"), Output("network-counts", "children"), Output("node-details", "children"),
                  *selection, Input("min-strength", "value"), Input("max-edges", "value"), Input("neighborhood", "value"),
                  Input("compare-step", "value"), Input("network", "tapNodeData"), Input("tabs", "value"))
    @logged("network")
    def network(export_id, trajectory_id, threshold, metric, index, min_strength, max_edges, neighborhood, compare_step, tapped, active_tab):
        if active_tab != "network":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold, metric)
        state = current(export_id, trajectory_id, threshold, metric, index)
        if not repository.available(export_id, "edges"):
            return [], "Network unavailable: this export has no endpoint-identified edges.", ""
        edge_steps = [state.step] if compare_step is None else [state.step, compare_step]
        edges = repository.select(export_id, "edges", trajectory_id, threshold=threshold, step=edge_steps)
        nodes_rows = repository.select(export_id, "components", trajectory_id, threshold=threshold, step=state.step)
        values = nodes_rows[nodes_rows.metric == metric].set_index("component").value.to_dict()
        nodes = sorted(nodes_rows.component.unique())
        inventory = repository.layout_inventory(export_id, trajectory_id)
        positions = figures.layout(inventory)
        current_edges = edges[edges.step == state.step]
        label = f"step {state.step}"
        if compare_step is not None and compare_step != state.step:
            current_edges = figures.edge_difference(edges[edges.step == compare_step], current_edges)
            label = f"difference: step {compare_step} (red, only A) vs step {state.step} (green, only B)"
        selected = (tapped or {}).get("id")
        elements, counts = figures.network_elements(nodes, current_edges, positions, values, selected,
            bool(neighborhood), min_strength, int(max_edges) if max_edges else None)
        text = (f"{label}: displaying {counts['nodes_displayed']}/{counts['nodes_total']} nodes and "
                f"{counts['edges_displayed']}/{counts['edges_total']} edges ({counts['edges_after_filters']} after filters)"
                f"{' — TRUNCATED display; full-graph metrics unchanged' if counts['truncated'] else ''}")
        details = ""
        if selected:
            rows = nodes_rows[nodes_rows.component == selected]
            details = f"{selected}\n" + "\n".join(f"{r.metric}: {r.value}" for r in rows.itertuples())
        return elements, text, details

    # -- research-question tabs ----------------------------------------------
    RQ_TABS = {"rq1_topology": "rq1", "rq_topo_hub": "rqth", "rq2_hubs": "rq2", "rq3_phases": "rq3"}

    @app.callback(*[Output(f"{prefix}-score-banner", "children") for prefix in RQ_TABS.values()],
                  *selection, Input("score", "value"), Input("tabs", "value"))
    @logged("score_banner")
    def score_banner(export_id, trajectory_id, threshold, metric, index, score, active_tab):
        # Settings without the selected replacement or score are left out of the plots: say which.
        if active_tab not in RQ_TABS:
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        meta = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
        replacement = meta.get("replacement_condition") or meta.get("replacement")
        missing = rq.missing_data(repository, export_id, trajectory_id, threshold, replacement, score)
        label = dict((o["value"], o["label"].rstrip(" ↑")) for o in SCORE_OPTIONS).get(score, score)
        banner = figures.missing_banner(missing, replacement, label)
        return tuple(banner if RQ_TABS[active_tab] == prefix else no_update for prefix in RQ_TABS.values())

    @shared(maxsize=8)
    def rq1_trends(threshold, replacement, manifests):
        return rq.topology_trends(repository, threshold, replacement)

    @app.callback(Output("rq1-liveness", "children"), Output("rq1-trends", "figure"),
                  *selection[:3], Input("rq1-trend-logx", "value"), Input("rq1-trend-stats", "value"),
                  Input("theme", "data"), Input("tabs", "value"))
    @logged("rq1")
    def rq1_view(export_id, trajectory_id, threshold, log_x, stats, theme, active_tab):
        if active_tab != "rq1_topology":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            note = html.Span("Feature tables are not built for this export yet — run "
                             "scripts/build_features.py (see RQ docs).", className="warn")
            return note, no_update
        dark = theme == "dark"
        replacement = selected_replacement(export_id, trajectory_id)
        trends = rq1_trends(threshold, replacement, grid_manifests())
        figure = figures.topology_trend_grid(trends, dark=dark, log_x=log_x == "log", stats=stats)
        live = trends["live"]
        banner = html.Span(
            f"Grid at threshold {threshold} · ablation {replacement} · {len(trends['tasks'])} tasks.",
            className="note") if live > .5 else html.Span(
            f"⚠ Near-empty influence networks on ~{(1-live)*100:.0f}% of checkpoints for ablation "
            f"{replacement} — topology metrics are degenerate here; try zero/noising or mean/noising, "
            f"or another threshold.", className="warn")
        return banner, figure

    @app.callback(Output("rqth-liveness", "children"), Output("rqth-table", "children"),
                  Output("rqth-equations", "children"),
                  Output("reg-ev-overall", "figure"), Output("reg-ev-grid", "figure"),
                  Output("reg-sig-overlap", "figure"), Output("reg-sig-overlap-note", "children"),
                  Output("reg-shared-sets", "children"),
                  *selection, Input("score", "value"), Input("rqth-prewhiten", "value"),
                  Input("rqth-maxlag", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("rq_topo_hub")
    def rq_topo_hub_view(export_id, trajectory_id, threshold, metric, index, score, prewhiten,
                         max_lag, theme, active_tab):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            note = html.Span("Feature tables are not built for this export yet — run "
                             "scripts/build_features.py (see RQ docs).", className="warn")
            return (note, *[no_update] * 7)
        dark = theme == "dark"
        replacement = selected_replacement(export_id, trajectory_id)
        grid = rq_topo_hub_grid(threshold, replacement, prewhiten, int(max_lag), score, grid_manifests())
        regression = grid["regression"]
        table = figures.rq1_regression_table(regression, dark=dark)
        equations = figures.rq1_equations(regression, prewhiten, dark=dark)
        ev_overall = figures.explained_variance_overall(rq.coefficient_contributions(grid), dark=dark)
        ev_grid = figures.explained_variance_grid(rq.explained_shares(regression), dark=dark)
        overlap = rq.significant_overlap(regression)
        live = regression["live"]
        banner = html.Span(
            f"Grid at threshold {threshold} · ablation {replacement} · {regression['n_settings']} "
            f"live settings · score on topology + hub turnover + hub composition predictors.",
            className="note") if live > .5 else html.Span(
            f"⚠ Near-empty influence networks on ~{(1-live)*100:.0f}% of checkpoints for ablation "
            f"{replacement} — topology metrics are degenerate here; try zero/noising or mean/noising, "
            f"or another threshold.", className="warn")
        return (banner, table, equations, ev_overall, ev_grid,
                figures.significant_overlap_heatmaps(overlap, dark=dark), figures.significant_overlap_note(overlap),
                figures.shared_sets_table(rq.shared_sets(regression), dark=dark))

    # Listens to the poll's `disabled`, which reg_fit_factors_view sets once the all-threshold fits behind
    # the SDs are there: drawn at once without them, then again with them.
    @app.callback(Output("reg-fit-quality", "figure"), Output("reg-fit-quality-note", "children"),
                  *selection[:3], Input("score", "value"), Input("rqth-prewhiten", "value"),
                  Input("reg-fit-poll", "disabled"), Input("theme", "data"), Input("tabs", "value"),
                  State("rqth-maxlag", "value"))
    @logged("reg_fit_quality")
    def reg_fit_quality_view(export_id, trajectory_id, threshold, score, prewhiten, _done, theme, active_tab,
                             max_lag):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            raise dash.exceptions.PreventUpdate
        replacement = selected_replacement(export_id, trajectory_id)
        # The lag only keys the cache here, so this reuses the grid behind the table.
        grid = rq_topo_hub_grid(threshold, replacement, prewhiten, int(max_lag), score, grid_manifests())
        fit = rq.fit_quality(grid["regression"])
        result = all_coefficients(grid_manifests())
        spread = (figures.threshold_spread(result["fits"], score, prewhiten, replacement)
                  if "fits" in result else None)
        note = figures.rq1_fit_quality_note(fit)
        if spread is None:
            note += (" The per-task SDs could not be computed." if "error" in result else
                     " The per-task SDs appear once every threshold is fitted.")
        return figures.rq1_fit_quality(fit, spread, dark=theme == "dark"), note

    @app.callback(Output("rqth-coefs", "figure"), Output("rqth-coef-note", "children"),
                  Output("rqth-coef-poll", "disabled"), Output("rqth-lag-dots", "figure"),
                  *selection[:3], Input("score", "value"), Input("rqth-prewhiten", "value"),
                  Input("rqth-coef-scope", "value"), Input("rqth-coef-poll", "n_intervals"),
                  Input("theme", "data"), Input("tabs", "value"), Input("rqth-maxlag", "value"))
    @logged("rqth_coefs")
    def rqth_coefs_view(export_id, trajectory_id, threshold, score, prewhiten, scope, _tick, theme,
                        active_tab, max_lag):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            raise dash.exceptions.PreventUpdate
        dark = theme == "dark"
        replacement = selected_replacement(export_id, trajectory_id)
        grid = rq_topo_hub_grid(threshold, replacement, prewhiten, int(max_lag), score, grid_manifests())
        selected = rq.setting_coefficients(grid["regression"], threshold, replacement)

        def message(text):
            figure = figures.empty(title, text)
            return figures.apply_dark(figure) if dark else figure

        def lag_dots(pooled):
            """Lead-lag timing at the selected setting, with the rows in the order of the coefficient plot."""
            return figures.leadlag_dots(rq.lag_overview(grid["crosscorr"]),
                                        "Topology + hub lead-lag timing with the score", dark, order=list(pooled["coefs"]))

        if scope == "all":
            title = "Coefficient distributions · all thresholds and replacements"
            result = all_coefficients(grid_manifests())
            if "error" in result:
                return (message("Could not compute the coefficients"),
                        html.Span(result["error"], className="warn"), True, lag_dots(selected))
            if "pooled" not in result:
                done, total = result.get("progress", (0, 0))
                return (message("Fitting every threshold × replacement (a few minutes, once)… "
                                + (f"{done} of {total} runs" if total else "")), "", False, lag_dots(selected))
            pooled = result["pooled"][score, prewhiten]
        else:
            title = f"Coefficient distributions · threshold {threshold:g} · {replacement}"
            pooled = selected
        return (figures.coefficient_distributions(pooled, title, dark=dark),
                figures.coefficient_note(pooled, scope), True, lag_dots(pooled))

    @app.callback(Output("reg-fit-factors", "figure"), Output("reg-fit-note", "children"),
                  Output("reg-fit-poll", "disabled"),
                  *selection[:3], Input("score", "value"), Input("rqth-prewhiten", "value"),
                  Input("reg-fit-poll", "n_intervals"), Input("theme", "data"), Input("tabs", "value"))
    @logged("reg_fit_factors")
    def reg_fit_factors_view(export_id, trajectory_id, threshold, score, prewhiten, _tick, theme, active_tab):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        dark = theme == "dark"
        title = "Combined fit — adjusted R² by factor"

        def message(text):
            figure = figures.empty(title, text)
            return figures.apply_dark(figure) if dark else figure

        result = all_coefficients(grid_manifests())
        if "error" in result:
            return message("Could not compute the fits"), html.Span(result["error"], className="warn"), True
        if "fits" not in result:
            done, total = result.get("progress", (0, 0))
            return (message("Fitting every threshold × replacement (a few minutes, once)… "
                            + (f"{done} of {total} runs" if total else "")), "", False)
        replacement = selected_replacement(export_id, trajectory_id)
        labels = {o["value"]: o["label"].rstrip(" ↑") for o in SCORE_OPTIONS}
        summaries = rq.fit_vs_factors(result["fits"], score, prewhiten, threshold, replacement)
        note = html.Span(f"Mean adjusted R² over (task, size) settings; each factor holds the other knobs at "
                         f"threshold {threshold:g} · {replacement} · {labels.get(score, score)} · {prewhiten}. "
                         f"Boxes: distribution over model sizes, dashed diamond = mean ± 1 SD. Task "
                         f"bands: ± 1 SD over model sizes. Dark line and band: mean ± 1 SD of the "
                         f"task means. Undefined fits count as 0.", className="note")
        return figures.fit_factor_grid(summaries, labels, dark=dark), note, True

    @app.callback(Output("reg-best-radar", "figure"), Output("reg-best-table", "children"),
                  Output("reg-best-note", "children"),
                  Output("reg-best-poll", "disabled"),
                  Input("rqth-prewhiten", "value"), Input("reg-best-min", "value"),
                  Input("reg-best-layout", "value"),
                  Input("reg-best-poll", "n_intervals"), Input("theme", "data"), Input("tabs", "value"))
    @logged("reg_best_settings")
    def reg_best_settings_view(prewhiten, min_checkpoints, layout, _tick, theme, active_tab):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        dark = theme == "dark"

        def message(text):
            figure = figures.empty("Experimental settings compared", text)
            return figures.apply_dark(figure) if dark else figure

        result = all_coefficients(grid_manifests())
        if "error" in result:
            return message("Could not compute the fits"), "", html.Span(result["error"], className="warn"), True
        if "fits" not in result:
            done, total = result.get("progress", (0, 0))
            return (message("Fitting every threshold × replacement (a few minutes, once)… "
                            + (f"{done} of {total} runs" if total else "")), "", "", False)
        labels = {o["value"]: o["label"].rstrip(" ↑") for o in SCORE_OPTIONS}
        best = rq.supported_configurations(result["fits"], prewhiten, min_checkpoints)
        note = (f"{len(best['rows'])} configurations meet the minimum ({best['tried']} tried), over "
                f"{best['n_settings']} task × size settings. Each axis runs from the worst of them (inner ring) to "
                f"the best (rim), so small differences look large: read the values under each axis name. "
                f"Prewhitening: {figures.PREWHITEN_LABELS[prewhiten]}.")
        if best["partial_scores"]:
            names = ", ".join(labels.get(s, s) for s in best["partial_scores"])
            note += f" Not eligible, because it is not recorded in every setting: {names}."
        if prewhiten == "none":
            note += " Raw levels share the training trend, which inflates R²."
        return (figures.best_settings_radar(rq.radar_profiles(best), labels, split=layout == "split", dark=dark),
                figures.best_settings_table(best, labels, dark=dark), note, True)

    # Every metric of every setting takes seconds to load, so the two panels below share it.
    @shared(maxsize=4)
    def metric_settings(threshold, replacement, manifests):
        return rq.metric_settings(repository, threshold, replacement)

    @shared(maxsize=8)
    def comovement_grid(threshold, replacement, prewhiten, manifests):
        return rq.metric_comovement(repository, threshold, replacement, prewhiten, "all",
                                    settings=metric_settings(threshold, replacement, manifests))

    @shared(maxsize=8)
    def pairs_grid(threshold, replacement, axis, prewhiten, manifests):
        return rq.cross_setting_all(repository, threshold, replacement, axis, prewhiten,
                                    settings=metric_settings(threshold, replacement, manifests))

    @app.callback(Output("reg-comovement", "figure"),
                  *selection[:3], Input("rqth-prewhiten", "value"), Input("reg-comovement-scope", "value"),
                  Input("theme", "data"), Input("tabs", "value"))
    @logged("reg_comovement")
    def reg_comovement_view(export_id, trajectory_id, threshold, prewhiten, scope, theme, active_tab):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            raise dash.exceptions.PreventUpdate
        replacement = selected_replacement(export_id, trajectory_id)
        if scope == "all":
            data = comovement_grid(threshold, replacement, prewhiten, grid_manifests())
        else:
            data = rq.metric_comovement(repository, threshold, replacement, prewhiten, "selected",
                                        export_id, trajectory_id)
        return figures.metric_comovement_heatmap(data, dark=theme == "dark")

    @app.callback(Output("reg-pairs", "figure"),
                  *selection[:3], Input("rqth-prewhiten", "value"),
                  Input("reg-pairs-scope", "value"), Input("reg-pairs-axis", "value"),
                  Input("theme", "data"), Input("tabs", "value"))
    @logged("reg_pairs")
    def reg_pairs_view(export_id, trajectory_id, threshold, prewhiten, scope, pairs_axis, theme, active_tab):
        if active_tab != "rq_topo_hub":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            raise dash.exceptions.PreventUpdate
        dark = theme == "dark"
        if scope == "all":
            data = pairs_grid(threshold, selected_replacement(export_id, trajectory_id), pairs_axis,
                              prewhiten, grid_manifests())
            return figures.rq1_pairs_all(data, pairs_axis, dark=dark)
        pairs_data = rq.cross_setting(repository, export_id, trajectory_id, threshold, pairs_axis, prewhiten)
        _, model, task = repository.identify(export_id)
        # The selected setting is the reference; its own column (r = 1) is kept and marked "(selected)".
        label = (f"{task} (selected) vs other tasks · {_short_model(model)}" if pairs_axis == "task"
                 else f"{_short_model(model)} (selected) vs other sizes · {task}")
        pairs = (figures.rq1_pairs(pairs_data["matrix"], pairs_data["rows"], pairs_data["cols"],
                                   pairs_data["band"], f"All metrics, {label}",
                                   selected=pairs_data["selected"])
                 if pairs_data and len(pairs_data["cols"]) > 1 else figures.empty(
                     label, "No sibling exports with a matching ablation were found"))
        if dark:
            figures.apply_dark(pairs)
        return pairs

    def selected_replacement(export_id, trajectory_id):
        current = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
        return current.get("replacement_condition") or current.get("replacement")

    # Both read every setting; `manifests` in the key drops results of superseded exports.
    @shared(maxsize=8)
    def rq1_grid(threshold, replacement, prewhiten, max_lag, score, manifests):
        return rq.grid_system(repository, threshold, replacement, prewhiten, max_lag, score=score)

    @shared(maxsize=8)
    def rq_topo_hub_grid(threshold, replacement, prewhiten, max_lag, score, manifests):
        return rq.grid_topology_hub(repository, threshold, replacement, prewhiten, max_lag, score=score)

    @shared(maxsize=16)
    def threshold_fits(replacement, prewhiten, score, manifests):
        # Reads every setting (seconds); `manifests` in the key drops results of superseded exports.
        return rq.threshold_fits(repository, replacement, (score,), (prewhiten,))

    def grid_manifests():
        return tuple((eid, repository.entry(eid)["manifest_sha256"])
                     for eid in rq.latest_full_exports(repository).export_id)

    # The all-configurations search takes tens of seconds, so it runs once per set of exports in a background thread that the page polls.
    search, search_lock = {}, threading.Lock()

    def run_search(result):
        try:
            result["best"] = rq.best_configurations(repository, tuple(o["value"] for o in SCORE_OPTIONS))
        except Exception as exc:
            result["error"] = str(exc)
            if job is not None:
                job.event("callback_error", severity="ERROR", callback="rq1_best_config", message=str(exc),
                          traceback=traceback.format_exc())

    # Fits at every threshold and replacement take minutes: started when first asked for, then kept in
    # memory and, with a cache_root, on disk for the next start.
    pooling, pooling_scores = {}, tuple(o["value"] for o in SCORE_OPTIONS)

    def run_pooling(result, path):
        try:
            out = rq.topology_hub_coefficients(
                repository, pooling_scores, rq.PREWHITEN_METHODS,
                progress=lambda done, total: result.update(progress=(done, total)))
            result.update(out)
        except Exception as exc:
            result["error"] = f"Could not compute the coefficients: {exc}"
            if job is not None:
                job.event("callback_error", severity="ERROR", callback="rqth_coefs", message=str(exc),
                          traceback=traceback.format_exc())
            return
        if path is not None:
            try:
                fitcache.save(path, out)
            except Exception as exc:  # the results are in memory: only the next start is slower
                if job is not None:
                    job.event("fit_cache_error", severity="WARNING", path=str(path), message=str(exc))

    def all_coefficients(manifests):
        """Shared result dict for these exports: read from disk if saved, else filled by a background
        job (progress, then pooled or error)."""
        with search_lock:
            if pooling.get("manifests") != manifests:
                root = config.get("cache_root")
                path = fitcache.fits_path(root, manifests, pooling_scores, rq.PREWHITEN_METHODS) if root else None
                saved = fitcache.load(path) if path is not None else None
                pooling.update(manifests=manifests, result=saved or {})
                if saved is None:
                    threading.Thread(target=run_pooling, args=(pooling["result"], path), daemon=True).start()
            return pooling["result"]

    @app.callback(Output("rq2-turnover", "figure"), Output("rq2-turnover-table", "children"),
                  Output("rq2-turnover-equations", "children"),
                  Output("rq2-turnover-crosscorr", "children"), Output("rq2-scree", "figure"),
                  Output("rq2-composition", "figure"), Output("rq2-composition-table", "children"),
                  Output("rq2-composition-equations", "children"),
                  Output("rq2-composition-crosscorr", "children"), Output("rq2-overlap", "figure"),
                  Output("rq2-overlap-members", "children"), Output("rq2-churn-summary", "figure"),
                  *selection, Input("score", "value"), Input("rq2-quantile", "value"), Input("rq2-fixedk", "value"),
                  Input("rq2-maxlag", "value"), Input("rq2-prewhiten", "value"),
                  Input("log-x", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("rq2")
    def rq2_view(export_id, trajectory_id, threshold, metric, index, score, quantile, fixed_k, max_lag,
                 prewhiten, log_x, theme, active_tab):
        if active_tab != "rq2_hubs":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold, metric)
        if not repository.available(export_id, "trajectory_metric_features"):
            note = figures.empty("RQ2 — hubs", "Feature tables not built; run scripts/build_features.py")
            if theme == "dark":
                figures.apply_dark(note)
            empty_note = html.Span("Feature tables not built.", className="warn")
            return (note, empty_note, empty_note, [], note, note, empty_note, empty_note, [], note,
                    empty_note, note)
        dark = theme == "dark"
        quantile = float(quantile)
        state = current(export_id, trajectory_id, threshold, metric, index, log_x=log_x, quantile=quantile)
        meta = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
        replacement = meta.get("replacement_condition") or meta.get("replacement")
        model = repository.identify(export_id)[1]

        # Per-setting series (intuition) + the grid cross-correlation (the actual result, like RQ1).
        rows, cc = rq.hub_turnover(repository, export_id, trajectory_id, threshold, metric, quantile,
                                   method=prewhiten, score=score)
        turnover = figures.rq2_turnover(rows, state.log_x) if not rows.empty else figures.empty("RQ2 — hub turnover")
        if cc is not None:
            turnover.add_annotation(text=f"selected setting — churn ↔ score lag-0 {cc['lag0']:.2f}, peak lag "
                                    f"{cc['peak_lag']} ({cc['peak_value']:.2f}; band ±{cc['band']:.2f})",
                                    showarrow=False, x=0, y=1.1, xref="paper", yref="paper", font_size=11)
        grid = rq.grid_turnover(repository, threshold, replacement, quantile, prewhiten, int(max_lag), score=score)
        turnover_table = figures.rq2_turnover_table(grid, dark=dark)
        turnover_equations = figures.rq2_equations(grid, "turnover", dark=dark)
        turnover_dots = dcc.Graph(figure=figures.leadlag_dots(
            rq.lag_overview(grid["crosscorr"]), "RQ2 — hub turnover lead-lag timing with the score", dark))
        turnover_heatmaps = [dcc.Graph(figure=figures.rq1_crosscorr_task(
            task, grid["crosscorr"]["per_task"][task], grid["crosscorr"]["lags"], dark=dark,
            title=f"RQ2 — hub turnover ↔ score lead-lag · {task}")) for task in grid["crosscorr"]["tasks"]]
        turnover_cc = [turnover_dots, html.Details(
            [html.Summary("Full cross-correlation heatmaps (per task, every lag)"), *turnover_heatmaps],
            className="rq-drilldown")]

        scree = figures.scree_grid(rq.grid_scree(repository, threshold, replacement, metric, state.step),
                                   metric, state.step, dark=dark)

        composition = figures.composition_metric_grid(
            rq.grid_composition_metrics(repository, threshold, replacement, model, quantile),
            model, dark=dark, log_x=state.log_x)

        # Time-series analysis of the composition panel: each hub component-type fraction ↔ score.
        comp_grid = rq.grid_composition_dynamics(repository, threshold, replacement, metric, quantile,
                                                 prewhiten, int(max_lag), score=score)
        composition_table = figures.rq2_turnover_table(comp_grid, dark=dark, quantity="hub composition fraction",
                                                       series_label="component-type share")
        composition_equations = figures.rq2_equations(comp_grid, "composition", dark=dark)
        composition_dots = dcc.Graph(figure=figures.leadlag_dots(
            rq.lag_overview(comp_grid["crosscorr"]), "RQ2 — hub composition lead-lag timing with the score", dark))
        composition_heatmaps = [dcc.Graph(figure=figures.rq1_crosscorr_task(
            task, comp_grid["crosscorr"]["per_task"][task], comp_grid["crosscorr"]["lags"], dark=dark,
            title=f"RQ2 — hub composition ↔ score lead-lag · {task}")) for task in comp_grid["crosscorr"]["tasks"]]
        composition_cc = [composition_dots, html.Details(
            [html.Summary("Full cross-correlation heatmaps (per task, every lag)"), *composition_heatmaps],
            className="rq-drilldown")]

        overlaps = rq.grid_overlap_metrics(repository, export_id, trajectory_id, threshold, state.step, quantile)
        overlap_fig = figures.overlap_metric_grid(overlaps, figures._size_label(model), dark=dark)
        members = dcc.Graph(figure=figures.hub_membership_grid(
            rq.hub_membership(repository, export_id, trajectory_id, threshold, state.step, quantile),
            state.step, dark=dark))

        churn_summary = rq.grid_churn_level(repository, threshold, replacement, quantile, score=score)
        churn_fig = figures.rq2_churn_summary(churn_summary, dark=dark)
        if dark:
            figures.apply_dark(turnover)
        return (turnover, turnover_table, turnover_equations, turnover_cc, scree, composition,
                composition_table, composition_equations, composition_cc, overlap_fig, members, churn_fig)

    @shared(maxsize=8)
    def rq2_trends(threshold, replacement, quantile, manifests):
        return rq.grid_churn_trends(repository, threshold, replacement, quantile)

    # Apart from rq2_view, so that switching the layout does not recompute the whole tab.
    @app.callback(Output("rq2-churn-trends", "figure"), Output("rq2-persistence", "figure"),
                  *selection[:3], Input("rq2-quantile", "value"), Input("rq2-trend-stats", "value"),
                  Input("log-x", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("rq2_trends")
    def rq2_trends_view(export_id, trajectory_id, threshold, quantile, stats, log_x, theme, active_tab):
        if active_tab != "rq2_hubs":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        dark = theme == "dark"
        if not repository.available(export_id, "trajectory_metric_features"):
            note = figures.empty("RQ2 — hubs", "Feature tables not built; run scripts/build_features.py")
            if dark:
                figures.apply_dark(note)
            return note, note
        trends = rq2_trends(threshold, selected_replacement(export_id, trajectory_id), float(quantile), grid_manifests())
        options = dict(dark=dark, log_x=bool(log_x and "log" in log_x), stats=stats)
        return figures.churn_trend_grid(trends, **options), figures.hub_persistence_grid(trends, **options)

    @app.callback(Output("rq3-phase", "figure"), Output("rq3-universal-cut", "figure"),
                  Output("rq3-trend-matrix", "children"),
                  *selection, Input("score", "value"), Input("rq3-signal", "value"), Input("rq3-method", "value"),
                  Input("rq3-states", "value"), Input("log-x", "value"), Input("theme", "data"),
                  Input("tabs", "value"))
    @logged("rq3")
    def rq3_view(export_id, trajectory_id, threshold, metric, index, score, signal, method, k, log_x, theme, active_tab):
        if active_tab != "rq3_phases":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold, metric)
        dark = theme == "dark"
        if not repository.available(export_id, "trajectory_features"):
            note = figures.empty("RQ3 — phases", "Feature tables not built; run scripts/build_features.py")
            note = figures.apply_dark(note) if dark else note
            return note, note, html.Div("Feature tables not built.", className="note")
        log = bool(log_x and "log" in log_x)
        method_label = rq.PHASE_METHOD_LABELS.get(method, method)
        universal = rq.universal_phases(repository, export_id, trajectory_id, threshold, method, int(k), score=score)
        if universal is None:
            cut = figures.empty("RQ3 — universal cut", "No signals for the selected setting")
            cut = figures.apply_dark(cut) if dark else cut
            trend = html.Div("No signals for the selected setting.", className="note")
        else:
            cut = figures.rq3_universal_cut(universal, log, dark)
            trend = figures.rq3_trend_matrix(universal, dark)
        detail = rq.phase_detail(repository, export_id, trajectory_id, threshold, signal, method, int(k), score=score)
        if detail is None:
            phase = figures.empty("RQ3 — phases", f"No {signal} data for the selected setting")
            phase = figures.apply_dark(phase) if dark else phase
        else:
            phase = figures.rq3_phase_plot(detail["steps"], detail["values"], detail["labels"],
                                           detail["label"], method_label, log, dark)
        return phase, cut, trend

    @shared(maxsize=4)
    def rq3_signals(threshold, replacement, score, manifests):
        return rq.grid_signals(repository, threshold, replacement, score)

    @shared(maxsize=8)
    def rq3_grids(threshold, replacement, method, k, score, manifests):
        settings = rq3_signals(threshold, replacement, score, manifests)  # kept when only the detector changes
        return (rq.grid_phases(repository, threshold, replacement, method, k, score=score, settings=settings),
                rq.grid_phases_joint(repository, threshold, replacement, method, k, score=score, settings=settings))

    # Apart from the plots of the selected setting, which are ready in a second: the grids read every setting.
    @app.callback(Output("rq3-grid", "children"), Output("rq3-joint-grid", "children"),
                  *selection[:3], Input("score", "value"), Input("rq3-method", "value"),
                  Input("rq3-states", "value"), Input("theme", "data"), Input("tabs", "value"))
    @logged("rq3_grid")
    def rq3_grid_view(export_id, trajectory_id, threshold, score, method, k, theme, active_tab):
        if active_tab != "rq3_phases":
            raise dash.exceptions.PreventUpdate
        ready(export_id, trajectory_id, threshold)
        if not repository.available(export_id, "trajectory_features"):
            return [], []
        dark = theme == "dark"
        grid, joint = rq3_grids(threshold, selected_replacement(export_id, trajectory_id), method, int(k), score,
                                grid_manifests())
        grid_children = [dcc.Graph(figure=figures.rq3_phase_grid_task(
            task, grid["per_task"][task]["rows"], grid["per_task"][task]["steps"],
            grid["method_label"], dark=dark)) for task in grid["tasks"]]
        joint_children = [dcc.Graph(figure=figures.rq3_joint_grid_task(
            task, joint["per_task"][task]["rows"], joint["per_task"][task]["steps"],
            joint["method_label"], dark=dark, coverage=joint["per_task"][task]["coverage"]))
            for task in joint["tasks"]]
        return grid_children, joint_children

    @app.callback(Output("status-table", "data"), Input("status-interval", "n_intervals"), Input("refresh", "n_clicks"))
    @logged("status")
    def status(_tick, _refresh):
        return attempts(config.get("log_root", "logs"), limit=int(config.get("status_attempts", 100)))

    @app.callback(Output("log-tail", "children"), Input("status-table", "selected_rows"), Input("severity", "value"),
                  Input("status-interval", "n_intervals"), State("status-table", "data"))
    @logged("log_tail")
    def log_tail(selected, severity, _tick, rows):
        if not selected or not rows:
            return "Select an attempt to show its bounded console tail."
        row = rows[selected[0]]
        resume = f"\nResume: {row.get('resume_command')}" if row.get("resume_command") else ""
        return f"{row['directory']}{resume}\n\n" + tail(row["directory"], max_bytes=int(config.get("log_tail_bytes", 20000)), severity=severity)

    @app.callback(Output("share-link", "value"), *selection, Input("axis", "value"), Input("log-x", "value"))
    @logged("share")
    def share(export_id, trajectory_id, threshold, metric, index, axis, log_x):
        ready(export_id, trajectory_id)
        return current(export_id, trajectory_id, threshold, metric, index, axis=axis, log_x=log_x).query()

    @app.callback(Output("download", "data"), Input("export-view", "n_clicks"), Input("export-chart", "n_clicks"),
                  Input("export-ranking", "n_clicks"), Input("export-table", "n_clicks"), *[State(i.component_id, i.component_property) for i in selection],
                  State("pinned", "value"), State("axis", "value"), State("log-x", "value"), State("quantile", "value"),
                  State("compare", "value"), State("overview-graph", "figure"), prevent_initial_call=True)
    @logged("export")
    def download(_v, _c, _r, _t, export_id, trajectory_id, threshold, metric, index, pinned, axis, log_x, quantile, others, figure):
        ready(export_id, trajectory_id, ctx.triggered_id)
        state = current(export_id, trajectory_id, threshold, metric, index, pinned, axis, log_x, quantile)
        state.compare = others or []
        meta = provenance(repository, state)
        meta["view"] = json.loads(state.to_json())["state"]
        if job is not None:
            job.event("dashboard_export", kind=ctx.triggered_id, export_id=export_id, trajectory_id=trajectory_id, step=state.step)
        name = f"{repository.entry(export_id)['name']}-step{state.step}"
        if ctx.triggered_id == "export-view":
            return dict(content=state.to_json(meta), filename=f"{name}-view.json")
        if ctx.triggered_id == "export-chart":
            import plotly.graph_objects as go
            return dict(content=chart_html(go.Figure(figure), meta, f"Overview {name}"), filename=f"{name}-overview.html")
        if ctx.triggered_id == "export-ranking":
            rows = repository.select(export_id, "components", trajectory_id, threshold=threshold, metric=metric, step=state.step)
            table = figures.ranking(rows, state.step, metric, top=None)
            return dcc.send_bytes(table_bytes(table, "csv", meta), f"{name}-{metric}-ranking.csv")
        rows = figures.checkpoint_summary(repository.select(export_id, "checkpoints", trajectory_id), threshold)
        return dcc.send_bytes(table_bytes(rows, "parquet", meta), f"{name}-checkpoints.parquet")

    return app
