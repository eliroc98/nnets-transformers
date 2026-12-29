"""Pure Plotly figure/table builders for the dashboard (no I/O, no model code).

Conventions kept visible: unsmoothed values, behavioral and graph quantities in
separate panels with their own units, step 0 drawn as a labeled initialization
marker on log axes, and display limits that never alter full-graph metrics.
"""
import colorsys
import math
import re
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html
from dash.development.base_component import Component
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from nnets_transformer.analysis.longitudinal import checkpoint_similarity
from .rq import HUB_CHURN_PREFIX, HUB_COMP_PREFIX, SIGNIFICANT_T, model_size_key, task_key


def _task_colors(tasks, dark=False):
    """Stable task -> colour map (canonical task order) shared across the fit-quality plots so a task
    keeps its colour from the size/performance plot to the threshold/ablation/task/score plot."""
    palette = PALETTE_DARK if dark else PALETTE
    return {task: palette[index % len(palette)] for index, task in enumerate(sorted(tasks, key=task_key))}

INIT_LABEL = "step 0 (initialization)"

# Calm, paper-friendly palette so a metric's median/mean/IQR read as one colour across panels.
PALETTE = ("#3d5a80", "#9b5523", "#4f7942", "#8a3b4a", "#5b7c99", "#b08900", "#6a5acd", "#7a7266")
PALETTE_DARK = ("#6b8cc0", "#d98a4e", "#7fb069", "#d98a9b", "#8fb3cc", "#e0c060", "#a99ae0", "#b8ae9e")
# Trajectory lines: ten colours (one per model size, never cycled) chosen for the largest minimum pairwise
# distance, also under simulated red-green colour blindness, on the light and the dark page.
LINE_PALETTE = ("#4f15ad", "#b76b1c", "#0ec7de", "#cc206f", "#a4c025", "#c06af7", "#5e5303", "#f78c9e", "#6071aa", "#772151")
LINE_PALETTE_DARK = ("#635aea", "#a24e10", "#40d1f7", "#f771a0", "#d4f729", "#b688fe", "#91921f", "#f3ae58", "#237961", "#b334ad")
INK = "#201c17"
MUTED = "#7a7266"
GRID = "#e3ded3"
INK_DARK = "#e9e4d9"
MUTED_DARK = "#a69d8e"
GRID_DARK = "#353025"
SERIF = "Iowan Old Style, Palatino Linotype, Palatino, Georgia, Cambria, serif"
SANS = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def _rgba(color, alpha):
    color = color.lstrip("#")
    r, g, b = (int(color[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _theme(figure, title=None):
    """Editorial/paper look: transparent canvas so the page tone shows through, serif titles."""
    figure.update_layout(template="plotly_white", colorway=list(PALETTE),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family=SANS, size=12, color=INK), hovermode="closest",
                         margin=dict(l=60, r=20, t=52, b=40),
                         legend=dict(font=dict(family=SANS, size=11, color=MUTED)))
    figure.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    if title is not None:
        figure.update_layout(title=dict(text=title, x=0, xanchor="left",
                                        font=dict(family=SERIF, size=16, color=INK)))
    return figure


def _hex_rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[i:i+2], 16) for i in (0, 2, 4))


# Light-theme colours that builders set explicitly on traces/shapes -> their dark counterparts.
_DARK_RGB = {_hex_rgb(light): _hex_rgb(dark) for light, dark in
             (*zip(PALETTE, PALETTE_DARK), *zip(LINE_PALETTE, LINE_PALETTE_DARK), (INK, INK_DARK), (MUTED, MUTED_DARK), (GRID, GRID_DARK))}

# White-midpoint / white-floor scales glare on a dark page: give them a floor near the page tone.
_DARK_FLOOR = "#2a261f"
_DARK_SCALES = {
    "Blues": [[0, _DARK_FLOOR], [.25, "#2d3a4f"], [.5, "#3f6191"], [.75, "#6f98cf"], [1, "#cfe0f5"]],
    # Same orientation as plotly's RdBu (0 = red, 1 = blue) so reversescale keeps working.
    "RdBu": [[0, "#f2a58c"], [.25, "#c0614f"], [.5, _DARK_FLOOR], [.75, "#4f80bb"], [1, "#a5c8ee"]],
}


def _scale_key(scale):
    return tuple((round(float(v), 4), str(c).replace(" ", "")) for v, c in scale)


_LIGHT_SCALES = {_scale_key(go.Heatmap(colorscale=name).colorscale): name for name in _DARK_SCALES}


def _dark_color(value):
    """Map one explicit light-theme colour (#rrggbb or rgb[a](...)) to dark; anything else is kept."""
    if not isinstance(value, str):
        return value
    text = value.strip().lower()
    if text.startswith("#") and len(text) == 7:
        rgb = _DARK_RGB.get(_hex_rgb(text))
        return "#%02x%02x%02x" % rgb if rgb else value
    if text.startswith("rgb"):
        parts = text[text.index("(")+1:text.rindex(")")].split(",")
        try:
            rgb = _DARK_RGB.get(tuple(int(float(p)) for p in parts[:3]))
        except ValueError:
            return value
        if rgb:
            alpha = parts[3].strip() if len(parts) > 3 else None
            return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})" if alpha else "rgb(%d,%d,%d)" % rgb
    return value


def _dark_patch(node):
    """Nested patch (only changed keys) recolouring explicit colours and known light colorscales."""
    patch = {}
    for key, value in node.items():
        if isinstance(value, dict):
            sub = _dark_patch(value)
            if sub:
                patch[key] = sub
        elif key == "colorscale" and isinstance(value, (list, tuple)) and value and not isinstance(value[0], str):
            name = _LIGHT_SCALES.get(_scale_key(value))
            if name:
                patch[key] = _DARK_SCALES[name]
        elif "color" in key:
            if isinstance(value, str):
                mapped = _dark_color(value)
                if mapped != value:
                    patch[key] = mapped
            elif isinstance(value, (list, tuple)) and any(isinstance(v, str) for v in value):
                mapped = [_dark_color(v) for v in value]
                if mapped != list(value):
                    patch[key] = mapped
    return patch


def apply_dark(figure):
    """Recolour an already-themed figure for dark mode (keeps the transparent canvas).

    Idempotent. Besides the layout chrome, it remaps colours the builders set explicitly from the
    light palette/ink (traces, bands, shapes, annotations) and swaps white-floor colorscales, so
    no builder needs its own dark branch for the figure to read on the dark page."""
    figure.update_layout(template="plotly_dark", colorway=list(PALETTE_DARK),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color=INK_DARK), legend=dict(font=dict(color=MUTED_DARK)),
                         title=dict(font=dict(color=INK_DARK)),
                         modebar=dict(bgcolor="rgba(0,0,0,0)", color=MUTED_DARK, activecolor=INK_DARK),
                         hoverlabel=dict(bordercolor=GRID_DARK, font=dict(family=SANS)))
    figure.update_xaxes(gridcolor=GRID_DARK, linecolor=GRID_DARK, zerolinecolor=GRID_DARK)
    figure.update_yaxes(gridcolor=GRID_DARK, linecolor=GRID_DARK, zerolinecolor=GRID_DARK)
    for trace in figure.data:
        patch = _dark_patch(trace.to_plotly_json())
        if patch:
            trace.update(patch)
    for item in (*figure.layout.shapes, *figure.layout.annotations):
        patch = _dark_patch(item.to_plotly_json())
        if patch:
            item.update(patch)
    return figure


def axis_positions(values, log_x):
    """Map training-axis values to plotted x; step/tokens 0 sits left of the first positive value on log axes."""
    values = [float(v) for v in values]
    if not log_x:
        return values, None
    positive = [v for v in values if v > 0]
    if not positive:
        return [1.0 for _ in values], 1.0
    zero_at = min(positive) / 4
    return [v if v > 0 else zero_at for v in values], (zero_at if any(v <= 0 for v in values) else None)


def training_axis(frame, axis):
    if axis == "tokens":
        if "tokens_seen" not in frame or frame.tokens_seen.isna().any():
            raise ValueError("tokens seen are unavailable for this trajectory")
        return frame.tokens_seen.astype(float), "Training tokens seen"
    return frame.step.astype(float), "Training step"


def _style_axis(figure, log_x, zero_at, title, rows):
    for row in range(1, rows+1):
        figure.update_xaxes(type="log" if log_x else "linear", row=row, col=1, showgrid=True)
    figure.update_xaxes(title_text=title + (" (log scale)" if log_x else ""), row=rows, col=1)
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL,
                         annotation_position="top right", annotation_font_size=10)


ASSUMED_WIDTH = 1000  # px; plots are as wide as the page, so horizontal titles wrap for a modest window


def _wrap(text, pixels, size):
    """Break a title at spaces so that each line fits in `pixels`; text with its own breaks is kept."""
    if not text or "<" in text:
        return text
    return "<br>".join(textwrap.wrap(text, max(8, int(pixels / (.62 * size))), break_long_words=False,
                                     break_on_hyphens=False))


def _extent(domains, position):
    """Share of the figure available to a title centred at `position`: its panel plus most of the gap
    to the nearest neighbouring panel."""
    domains = sorted({tuple(round(v, 6) for v in domain) for domain in domains})
    start, end = min(domains, key=lambda d: (abs(sum(d) / 2 - position), d[1] - d[0]))
    gaps = [d[0] - end for d in domains if d[0] >= end] + [start - d[1] for d in domains if d[1] <= start]
    return end - start + .9 * min(gaps, default=0)


def fit_titles(figure):
    """Wrap axis, row and column titles to the space of their panel, and make room for the extra lines.

    Applied to every dashboard figure just before it is sent. Idempotent. Bottom legends are moved
    below the tick labels and the x-axis title."""
    layout = figure.layout
    height, margin = layout.height or 450, layout.margin
    top, bottom = (80 if m is None else m for m in (margin.t, margin.b))
    plot_height = max(60, height - top - bottom)
    pixels = {"x": ASSUMED_WIDTH, "y": plot_height}
    domains, bottom_lines = {}, 0
    for name, axes in (("x", list(figure.select_xaxes())), ("y", list(figure.select_yaxes()))):
        by_id = {axis.plotly_name.replace("axis", ""): axis for axis in axes}
        domains[name] = [tuple(axis.domain or (0, 1)) for axis in axes if not axis.overlaying] or [(0, 1)]
        for axis in axes:
            if not axis.title.text:
                continue
            domain = by_id.get(axis.overlaying, axis).domain or (0, 1)
            axis.title.text = _wrap(axis.title.text, _extent(domains[name], sum(domain) / 2) * pixels[name],
                                    axis.title.font.size or 14)
            axis.automargin = True
            if name == "x":
                bottom_lines = max(bottom_lines, axis.title.text.count("<br>") + 1)
    right, extra_top = 0, 0
    for note in layout.annotations:
        if note.xref != "paper" or note.yref != "paper" or note.showarrow is not False or not note.text:
            continue
        size = note.font.size or 16
        if note.textangle == 90 and note.x > .9:  # row title in the right margin
            note.text = _wrap(note.text, _extent(domains["y"], note.y) * plot_height, size)
            right = max(right, (note.text.count("<br>") + 1) * 1.3 * size + 12)
        elif note.yanchor == "bottom" and note.xanchor == "center" and not note.textangle:  # column / panel title
            note.text = _wrap(note.text, _extent(domains["x"], note.x) * ASSUMED_WIDTH, size)
            if note.y > .98:
                extra_top = max(extra_top, note.text.count("<br>") * 1.3 * size)
    if right > (80 if margin.r is None else margin.r):
        figure.update_layout(margin_r=right)
    if extra_top and top < 60 + extra_top:
        figure.update_layout(margin_t=top + extra_top, height=height + extra_top)
    legend = layout.legend
    if legend.orientation == "h" and legend.y is not None and legend.y < 0:
        clearance = 30 + 20 * bottom_lines
        figure.update_layout(legend=dict(y=max(-2, min(legend.y, -clearance / plot_height)), yanchor="top"))
    return figure


def fit_all_titles(value):
    """fit_titles on every figure in a callback's return value, including graphs nested in components."""
    if isinstance(value, go.Figure):
        return fit_titles(value)
    if isinstance(value, (list, tuple)):
        for item in value:
            fit_all_titles(item)
    elif isinstance(value, Component):
        fit_all_titles(getattr(value, "figure", None))
        fit_all_titles(getattr(value, "children", None))
    return value


def _line_color(index):
    return LINE_PALETTE[index % len(LINE_PALETTE)]


def checkpoint_summary(checkpoints, threshold):
    """One row per checkpoint at the threshold; behavior is threshold-independent and deduplicated."""
    rows = checkpoints[checkpoints.threshold == threshold].sort_values("step")
    if rows.step.duplicated().any():
        raise ValueError("Duplicate checkpoint rows for one trajectory/threshold")
    return rows


def _metric_panel(figure, row, metric, summary, color, axis, log_x):
    """One overview panel for a component metric: mean (bold), median (light), IQR band."""
    summary = summary.sort_values("step")
    x_raw, _ = training_axis(summary, axis)
    x, _ = axis_positions(x_raw, log_x)
    band = _rgba(color, .15)
    figure.add_trace(go.Scatter(x=x, y=summary.q75, mode="lines", line=dict(width=0), showlegend=False,
                                hoverinfo="skip", legendgroup=metric), row=row, col=1)
    figure.add_trace(go.Scatter(x=x, y=summary.q25, mode="lines", line=dict(width=0), fill="tonexty",
                                fillcolor=band, name=f"{metric} IQR (q25–q75)", legendgroup=metric,
                                customdata=summary.step, hovertemplate="step %{customdata}<br>q25 %{y}<extra>%{fullData.name}</extra>"),
                     row=row, col=1)
    sd = summary["sd"] if "sd" in summary else pd.Series(np.nan, index=summary.index)
    figure.add_trace(_sd_band(x, summary["mean"], sd, color, .10, legendgroup=metric, name=f"{metric} mean ± SD"),
                     row=row, col=1)
    figure.add_trace(go.Scatter(x=x, y=summary["mean"], mode="lines", line=dict(width=2.6, color=color),
                                name=f"{metric} mean", legendgroup=metric, customdata=np.column_stack([summary.step, sd]),
                                hovertemplate="step %{customdata[0]}<br>mean %{y} ± %{customdata[1]:.3g} SD<extra>%{fullData.name}</extra>"), row=row, col=1)
    figure.add_trace(go.Scatter(x=x, y=summary["median"], mode="lines", opacity=.65,
                                line=dict(width=1.3, color=color, dash="dot"), name=f"{metric} median",
                                legendgroup=metric, customdata=summary.step,
                                hovertemplate="step %{customdata}<br>median %{y}<extra>%{fullData.name}</extra>"), row=row, col=1)


def overview(checkpoints, threshold, metric_summaries=None, axis="step", log_x=True, selected_step=None,
             behavior_label="Clean behavioral score"):
    metric_summaries = metric_summaries or {}
    metrics = list(metric_summaries)
    rows = checkpoint_summary(checkpoints, threshold)
    x_raw, title = training_axis(rows, axis)
    x, zero_at = axis_positions(x_raw, log_x)
    total = 4 + len(metrics)
    titles = ["Nodes (complete inventory vs active)", "Edges", "Density", behavior_label]
    titles += [f"{m} — mean ± SD (light band), median and IQR (darker band) across components" for m in metrics]
    # The behavior panel carries all three score types: the unbounded margin (left axis, task units)
    # and the bounded capability scores P(correct) and accuracy (right axis, [0, 1]).
    specs = [[{"secondary_y": row == 4}] for row in range(1, total+1)]
    figure = make_subplots(rows=total, cols=1, shared_xaxes=True, specs=specs,
                           vertical_spacing=max(.012, .04 - .004*len(metrics)), subplot_titles=titles)
    custom = np.stack([rows.step, rows.checkpoint.astype(str)], axis=-1)
    hover = "step %{customdata[0]} (%{customdata[1]})<br>%{y}<extra>%{fullData.name}</extra>"
    def trace(column, name, row, color, secondary=False, width=2, dash=None):
        if column in rows and rows[column].notna().any():
            figure.add_trace(go.Scatter(x=x, y=rows[column], name=name, mode="lines", customdata=custom,
                                        legendgroup=column, line=dict(color=color, width=width, dash=dash),
                                        hovertemplate=hover), row=row, col=1, secondary_y=secondary)
    trace("num_nodes", "nodes (inventory)", 1, LINE_PALETTE[0])
    trace("active_nodes", "active nodes", 1, LINE_PALETTE[1], dash="dash")
    trace("num_edges", "edges", 2, LINE_PALETTE[2])
    trace("density", "density", 3, LINE_PALETTE[3])
    trace("admissible_density", "admissible-pair density", 3, LINE_PALETTE[8], dash="dash")
    trace("clean_score", "clean score", 4, LINE_PALETTE[0], width=2.2)
    trace("legacy_induction_loss", "legacy induction loss", 4, LINE_PALETTE[6], dash="dot")
    trace("clean_normp", "capability: P(correct)", 4, LINE_PALETTE[1], secondary=True, width=1.8)
    trace("clean_accuracy", "capability: accuracy", 4, LINE_PALETTE[3], secondary=True, width=1.8, dash="dash")
    figure.update_yaxes(title_text="margin", row=4, col=1, secondary_y=False)
    if any(c in rows and rows[c].notna().any() for c in ("clean_normp", "clean_accuracy")):
        figure.update_yaxes(title_text="P(correct) · accuracy", range=[-.03, 1.03], showgrid=False,
                            row=4, col=1, secondary_y=True)
    for offset, metric in enumerate(metrics):
        _metric_panel(figure, 5+offset, metric, metric_summaries[metric], _line_color(offset), axis, log_x)
    if selected_step is not None and selected_step in set(rows.step):
        position = x[list(rows.step).index(selected_step)]
        figure.add_vline(x=position, line_color="#d62728", line_width=1.5)
    _style_axis(figure, log_x, zero_at, title, total)
    _theme(figure, "Training overview")
    figure.update_layout(height=max(820, 200*total), legend=dict(orientation="h", y=-.04/max(1, total/4)),
                         clickmode="event+select")
    return figure


def ranking(components, step, metric, top=25):
    rows = components[(components.step == step) & (components.metric == metric)][["component", "layer", "head", "value", "units"]]
    rows = rows.sort_values(["value", "component"], ascending=[False, True]).reset_index(drop=True)
    # Ties share the minimum rank.
    rows["rank"] = rows.value.rank(ascending=False, method="min").astype("Int64")
    return rows.head(top) if top else rows


def component_trajectories(components, metric, selected, axis="step", log_x=True, ranks=False, selected_step=None):
    rows = components[(components.metric == metric)].copy()
    if ranks:
        rows["value"] = rows.groupby("step").value.rank(ascending=False, method="min")
    figure = go.Figure()
    zero_at, title = None, "Training step"
    for index, component in enumerate(selected):
        series = rows[rows.component == component].sort_values("step")
        if series.empty:
            continue
        x_raw, title = training_axis(series, axis)
        x, zero_here = axis_positions(x_raw, log_x)
        zero_at = zero_at or zero_here
        color = _line_color(index)
        figure.add_trace(go.Scatter(x=x, y=series.value, mode="lines", name=component,
                                    legendgroup=component, line=dict(color=color, width=1.8),
                                    customdata=series.step, hovertemplate="step %{customdata}<br>%{y}<extra>%{fullData.name}</extra>"))
    figure.update_xaxes(type="log" if log_x else "linear", title_text=title + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text=f"{metric} rank (1 = highest)" if ranks else metric, autorange="reversed" if ranks else True)
    if not selected:
        figure.add_annotation(text="Pin components to follow them over training", showarrow=False, x=.5, y=.5, xref="paper", yref="paper")
    _theme(figure, f"Pinned component trajectories — {metric}")
    figure.update_layout(height=380)
    return figure


def heatmap(components, metric, top=30):
    """Metric-by-step heatmap for the components most often in the top ranks."""
    rows = components[components.metric == metric]
    if rows.empty:
        return go.Figure()
    pivot = rows.pivot_table(index="component", columns="step", values="value", aggfunc="first")
    order = pivot.mean(axis=1).sort_values(ascending=False).index[:top]
    pivot = pivot.loc[order]
    figure = go.Figure(go.Heatmap(z=pivot.values, x=[str(s) for s in pivot.columns], y=list(pivot.index),
                                  colorscale="Viridis", colorbar=dict(title=metric),
                                  hovertemplate="step %{x}<br>%{y}<br>%{z}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="Training step (recorded checkpoints, categorical)")
    _theme(figure, f"Top components by {metric} over training (heatmap)")
    figure.update_layout(height=max(320, 16*len(pivot)+120), margin=dict(l=160, r=20, t=50, b=60))
    return figure


def _member_label(members, limit=8):
    """Short hover label of the upper-tail members at a point; overflow is summarised."""
    members = list(members) if members is not None else []
    shown = ", ".join(str(m) for m in members[:limit])
    return shown + (f" … (+{len(members)-limit} more)" if len(members) > limit else "") or "—"


def roles(role_rows, metric, axis_steps=None, log_x=True):
    rows = role_rows[role_rows.metric == metric].sort_values("step")
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("Upper-tail set size (number of components above the quantile)",
                                           "Turnover and convergence (churn vs previous · Jaccard with final set)"))
    if rows.empty:
        return _theme(figure, f"Role dynamics — {metric}")
    x, zero_at = axis_positions(rows.step, log_x)
    members = np.stack([rows.step, [_member_label(m) for m in rows.members]], axis=-1)
    figure.add_trace(go.Scatter(x=x, y=rows["size"], mode="lines", name="upper-tail size", customdata=members,
                                legendgroup="upper-tail size", line=dict(color=LINE_PALETTE[0], width=1.8),
                                hovertemplate="step %{customdata[0]} · size %{y}<br>members: %{customdata[1]}<extra></extra>"), row=1, col=1)
    figure.add_trace(go.Scatter(x=x, y=rows.churn, mode="lines", name="turnover (1 − Jaccard to previous)", customdata=rows.step,
                                legendgroup="turnover (1 − Jaccard to previous)", line=dict(color=LINE_PALETTE[1], width=1.8),
                                hovertemplate="step %{customdata}<br>turnover %{y}<extra>%{fullData.name}</extra>"), row=2, col=1)
    figure.add_trace(go.Scatter(x=x, y=rows.final_jaccard, mode="lines", name="Jaccard with final checkpoint", customdata=rows.step,
                                legendgroup="Jaccard with final checkpoint", line=dict(color=LINE_PALETTE[2], width=1.8),
                                hovertemplate="step %{customdata}<br>Jaccard %{y}<extra>%{fullData.name}</extra>"), row=2, col=1)
    _style_axis(figure, log_x, zero_at, "Training step", 2)
    _theme(figure, f"Role dynamics — {metric}")
    figure.update_layout(height=520, legend=dict(orientation="h", y=-.12))
    return figure


def membership_change(role_rows, metric, step):
    rows = role_rows[role_rows.metric == metric].sort_values("step")
    steps = list(rows.step)
    if step not in steps:
        return {"entering": [], "leaving": [], "retained": [], "previous_step": None}
    index = steps.index(step)
    current = set(rows.iloc[index].members)
    previous = set(rows.iloc[index-1].members) if index else set()
    return {"entering": sorted(current-previous), "leaving": sorted(previous-current), "retained": sorted(current & previous),
            "previous_step": int(steps[index-1]) if index else None}


def similarity_matrix(components, metric, quantile):
    steps, matrix = checkpoint_similarity(components, metric, quantile)
    labels = [str(s) for s in steps]
    z = [[math.nan if v is None else v for v in row] for row in matrix]
    figure = go.Figure(go.Heatmap(z=z, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues",
                                  colorbar=dict(title="Jaccard"), hovertemplate="%{y} vs %{x}: %{z}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="step")
    figure.update_yaxes(type="category", title_text="step")
    _theme(figure, "Checkpoint-to-checkpoint Jaccard similarity of upper-tail sets")
    figure.update_layout(height=420)
    return figure


def compare(series, column, axis="step", log_x=True, label=None):
    """Overlay one graph quantity across compatible trajectories (dict label -> checkpoint rows)."""
    figure = go.Figure()
    zero_at = None
    title = "Training step"
    for index, (name, rows) in enumerate(series.items()):
        if column not in rows or rows[column].isna().all():
            continue
        x_raw, title = training_axis(rows, axis)
        x, zero_here = axis_positions(x_raw, log_x)
        zero_at = zero_at or zero_here
        color = _line_color(index)
        figure.add_trace(go.Scatter(x=x, y=rows[column], mode="lines", name=name, customdata=rows.step,
                                    legendgroup=name, line=dict(color=color, width=1.8),
                                    hovertemplate="step %{customdata}<br>%{y}<extra>%{fullData.name}</extra>"))
    figure.update_xaxes(type="log" if log_x else "linear", title_text=title + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    if not series:
        figure.add_annotation(text="Add runs to compare", showarrow=False, x=.5, y=.5, xref="paper", yref="paper")
    _theme(figure, f"Compare runs — {label or column}")
    figure.update_layout(height=380, yaxis_title=label or column, legend=dict(orientation="h", y=-.2))
    return figure


def behavior_facets(series_by_task, axis="step", log_x=True, colors=None):
    """Behavioral scores per task in separate panels: units differ across tasks. `colors` maps a run
    to its colour in the overlay above, so a run looks the same in both figures."""
    tasks = sorted(series_by_task)
    figure = make_subplots(rows=max(1, len(tasks)), cols=1, shared_xaxes=False,
                           subplot_titles=[f"{task} ({units})" for task, (units, _) in sorted(series_by_task.items())] or [""])
    for row, task in enumerate(tasks, 1):
        units, series = series_by_task[task]
        for index, (name, rows) in enumerate(series.items()):
            x_raw, _ = training_axis(rows, axis)
            x, _ = axis_positions(x_raw, log_x)
            color, label = (colors or {}).get(name, _line_color(index)), f"{task}: {name}"
            figure.add_trace(go.Scatter(x=x, y=rows.clean_score, mode="lines", name=label, legendgroup=label,
                                        line=dict(color=color, width=1.8)), row=row, col=1)
        figure.update_xaxes(type="log" if log_x else "linear", row=row, col=1)
    _theme(figure, "Behavioral scores by task")
    figure.update_layout(height=300*max(1, len(tasks)))
    return figure


# -- network ------------------------------------------------------------------
SITE_ORDER = {"embed": 0, "pos_embed": 1, "q": 2, "k": 3, "v": 4, "rot_q": 5, "rot_k": 6, "z": 7, "mlp": 8, "logits": 9}


def _site(component):
    if "embed" in component or component in {"emb", "pos_emb"}:
        return "pos_embed" if "pos" in component else "embed"
    if "mlp" in component:
        return "mlp"
    if component == "logits":
        return "logits"
    for site in ("rot_q", "rot_k", "q", "k", "v", "z"):
        if f"hook_{site}" in component or f"attn.{site}." in component:
            return site
    return "other"


def layout(inventory):
    """Deterministic positions from the complete inventory: columns by layer, rows by site/head."""
    rows = inventory.drop_duplicates("component").copy()
    rows["site"] = rows.component.map(_site)
    rows["order"] = rows.site.map(lambda s: SITE_ORDER.get(s, 99))
    rows["head_order"] = pd.to_numeric(rows["head"], errors="coerce").fillna(-1)
    rows = rows.sort_values(["layer", "order", "head_order", "component"])
    positions = {}
    for layer, group in rows.groupby("layer", sort=True):
        for index, component in enumerate(group.component):
            positions[component] = {"x": 220*(int(layer)+1), "y": 34*index}
    return positions


def network_elements(nodes, edges, positions, metric_values=None, selected=None, neighborhood=False,
                     min_strength=None, max_edges=300):
    """Display subset of a full graph. Returns (elements, counts); full-graph metrics are not recomputed."""
    total_edges = len(edges)
    shown = edges
    if min_strength is not None:
        shown = shown[shown.strength >= min_strength]
    if neighborhood and selected:
        shown = shown[(shown.source == selected) | (shown.target == selected)]
    shown = shown.sort_values(["strength", "source", "target"], ascending=[False, True, True])
    filtered = len(shown)
    if max_edges is not None:
        shown = shown.head(max_edges)
    visible_nodes = list(nodes)
    if neighborhood and selected:
        visible_nodes = sorted({selected, *shown.source, *shown.target} & set(nodes))
    values = metric_values or {}
    top = max([abs(v) for v in values.values() if v is not None and not math.isnan(v)] or [1]) or 1
    elements = []
    for node in visible_nodes:
        value = values.get(node)
        size = 14 + 26*(abs(value)/top if value is not None and not math.isnan(value) else 0)
        elements.append({"data": {"id": node, "label": node.replace("blocks.", "").replace("hook_", ""), "value": value,
                                  "size": size}, "position": positions.get(node, {"x": 0, "y": 0}),
                         "classes": "selected" if node == selected else ""})
    for row in shown.itertuples():
        elements.append({"data": {"id": f"{row.source}->{row.target}", "source": row.source, "target": row.target,
                                  "strength": float(row.strength), "width": 1+4*min(1., float(row.strength)/2)},
                         "classes": getattr(row, "change", "") or ""})
    counts = {"nodes_total": len(nodes), "nodes_displayed": len(visible_nodes), "edges_total": total_edges,
              "edges_after_filters": filtered, "edges_displayed": len(shown),
              "truncated": len(shown) < total_edges}
    return elements, counts


# -- research-question tabs ---------------------------------------------------
STAR = "✶"


def missing_banner(missing, replacement, score_label):
    """Warning naming the settings left out of the plots (rq.missing_data), or None if none are."""
    parts = []
    if missing["selected"]:
        parts.append(f"⚠ The selected setting has no {score_label}: plots that need the score leave it out.")
    tasks_by_model = {}
    for task, model in missing["settings"]:
        tasks_by_model.setdefault(model, []).append(task)
    for key, label in (("replacement", f"replacement {replacement}"), ("score", score_label)):
        absent = {}
        for task, model in missing[key]:
            absent.setdefault(model, []).append(task)
        if absent:
            listed = "; ".join(
                f"{model} ({'all tasks' if len(tasks) == len(tasks_by_model[model]) else ', '.join(tasks)})"
                for model, tasks in absent.items())
            parts.append(f"⚠ {len(missing[key])} of {len(missing['settings'])} grid settings have no {label} "
                         f"and are not plotted{' (topology-only plots keep them)' if key == 'score' else ''}: {listed}.")
    return html.Div([html.P(part) for part in parts], className="warn") if parts else None


def empty(title, message="No data for this selection"):
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, x=.5, y=.5, xref="paper", yref="paper")
    return _theme(figure, title)


def _stars(values, band):
    return [[STAR if (v is not None and not math.isnan(v) and abs(v) > band) else "" for v in row] for row in values]


def rq1_system(result, steps):
    """RQ1 core: standardized coefficients of the single topology→performance model, plus the
    observed-vs-fitted behavioral change (both on first-differenced series)."""
    names, coef, t = result["names"], list(result["coef"]), list(result["t"])
    stars = [f"{c:.2f}{STAR}" if abs(tv) > 2 else f"{c:.2f}" for c, tv in zip(coef, t)]
    figure = make_subplots(rows=2, cols=1, vertical_spacing=.14,
        subplot_titles=(f"Standardized coefficients — adjusted R² = {result['adj_r2']:.2f} "
                        f"(n = {result['n']}, first-differenced; ✶ = |t| &gt; 2)",
                        "Observed vs fitted behavioral change (first-differenced)"))
    colors = [PALETTE[0] if c >= 0 else PALETTE[3] for c in coef]
    figure.add_trace(go.Bar(x=names, y=coef, marker_color=colors, text=stars, textposition="outside",
                            hovertemplate="%{x}<br>coef %{y:.3f}<extra></extra>"), row=1, col=1)
    x = [str(s) for s in (steps[1:] if steps is not None and len(steps) > 1 else range(len(result["y"])))][:len(result["y"])]
    figure.add_trace(go.Scatter(x=x, y=result["y"], mode="lines", name="observed Δ",
                                line=dict(color=MUTED, width=1.4)), row=2, col=1)
    figure.add_trace(go.Scatter(x=x, y=result["fitted"], mode="lines", name="fitted Δ",
                                line=dict(color=PALETTE[0], width=2.2)), row=2, col=1)
    figure.update_xaxes(title_text="topology metric", row=1, col=1)
    figure.update_xaxes(type="category", title_text="training step (differenced)", row=2, col=1)
    _theme(figure, "RQ1 — topology metrics jointly explaining behavioral change")
    figure.update_layout(height=620, showlegend=True, legend=dict(orientation="h", y=-.12))
    return figure


def rq1_crosscorr(cc_by_metric, band, title="RQ1 — lead-lag cross-correlation (prewhitened)"):
    """Heatmap of metric × lag prewhitened cross-correlation with the behavioral score; a star
    marks cells beyond the ±1.96/√n_eff band. Positive lag = metric leads performance."""
    metrics = list(cc_by_metric)
    if not metrics:
        return _theme(go.Figure(), title)
    lags = cc_by_metric[metrics[0]]["lags"]
    z = [cc_by_metric[m]["values"] for m in metrics]
    figure = go.Figure(go.Heatmap(z=z, x=[str(l) for l in lags], y=metrics, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, colorbar=dict(title="corr"),
        text=_stars(z, band), texttemplate="%{text}",
        hovertemplate="%{y}<br>lag %{x}: %{z:.2f}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="lag (checkpoints; &gt;0 = metric leads performance)")
    _theme(figure, title)
    figure.update_layout(height=max(300, 34 * len(metrics) + 150), margin=dict(l=150, r=20, t=50, b=50))
    return figure


def _family_lines(figure, metrics, columns=False):
    """Separate the metric families (topology, hub turnover, hub shares per centrality) of a heatmap whose
    rows, and optionally columns, are `metrics`."""
    def family(name):
        kind, _, rest = name.partition(": ")
        return (kind, rest.partition("/")[0]) if kind == HUB_COMP_PREFIX else kind if kind == HUB_CHURN_PREFIX else ""
    for index in range(1, len(metrics)):
        if family(metrics[index]) != family(metrics[index - 1]):
            figure.add_hline(y=index - .5, line_color=MUTED, line_width=1)
            if columns:
                figure.add_vline(x=index - .5, line_color=MUTED, line_width=1)


def rq1_pairs(matrix, row_labels, col_labels, band, title, selected=None):
    """Generic significance-starred heatmap for cross-task / cross-size metric comparisons.
    `selected` names the column of the selected setting itself, which is labelled as such."""
    col_labels = [f"{label} (selected)" if label == selected else label for label in col_labels]
    if not row_labels or not col_labels:
        return _theme(go.Figure(), title)
    figure = go.Figure(go.Heatmap(z=matrix, x=col_labels, y=[predictor_alias(row) for row in row_labels], zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, colorbar=dict(title="corr"),
        text=_stars(matrix, band), texttemplate="%{text}",
        hovertemplate="%{y}<br>%{x}: %{z:.2f}<extra></extra>"))
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category", autorange="reversed", dtick=1)
    _family_lines(figure, row_labels)
    _theme(figure, title)
    figure.update_layout(height=max(300, 22 * len(row_labels) + 190), margin=dict(l=300, r=20, t=50, b=120))
    return figure


def rq1_pairs_all(data, axis, dark=False):
    """Aggregate cross-setting heatmap: mean correlation over every pair of tasks (or sizes)."""
    varied = "tasks" if axis == "task" else "model sizes"
    title = f"How similarly each metric evolves across {varied} (mean ± SD over all pairs)"
    rows, cols, cells = data["rows"], data["cols"], data["cells"]
    if not rows or not cols:
        figure = empty(title, "Fewer than two settings share a fixed size or task at this threshold / ablation")
        return apply_dark(figure) if dark else figure
    table = [[cells[row, col] for col in cols] for row in rows]
    labels = [_size_label(col) if axis == "task" and col != "all" else col for col in cols]
    text = [["" if not c["n"] else f"{round(c['mean'], 2) + 0.0:.2f}" + (f" ± {c['sd']:.2f}" if c["n"] > 1 else "")
             for c in row] for row in table]
    figure = go.Figure(go.Heatmap(
        z=[[c["mean"] for c in row] for row in table], x=labels, y=[predictor_alias(row) for row in rows], zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, colorbar=dict(title="mean r"), text=text, texttemplate="%{text}",
        customdata=[[[c["low"], c["high"], c["share"] * 100, c["n"], c["sd"]] for c in row] for row in table],
        hovertemplate="%{y}<br>%{x}: mean r %{z:.2f} ± %{customdata[4]:.2f} SD<br>range %{customdata[0]:.2f} to %{customdata[1]:.2f}"
                      "<br>%{customdata[2]:.0f}% of %{customdata[3]} pairs beyond their noise band<extra></extra>"))
    figure.add_vline(x=len(cols) - 1.5, line_color=MUTED, line_width=2)
    figure.update_xaxes(type="category", title_text="model size (pairs of tasks)" if axis == "task"
                        else "task (pairs of model sizes)")
    figure.update_yaxes(type="category", autorange="reversed", dtick=1)
    _family_lines(figure, rows)
    _theme(figure, title)
    figure.update_layout(height=max(300, 24 * len(rows) + 160), margin=dict(l=300, r=20, t=50, b=70))
    return apply_dark(figure) if dark else figure


def _size_label(model):
    """Compact model label for grid headers/rows (pythia-160m -> 160m)."""
    return str(model).split("/")[-1].replace("pythia-", "")


_SITE_WORDS = {"q": "Q", "k": "K", "v": "V", "z": "Z", "rot_q": "RotQ", "rot_k": "RotK", "pre": "Pre"}


def site_label(site_type):
    """Hub-composition site-type label: 'attn.z' -> 'Attn Z', 'mlp.post' -> 'MLP', 'hook_embed' -> 'Embed'."""
    site = str(site_type)
    if site in ("hook_embed", "embed"):
        return "Embed"
    if site in ("hook_pos_embed", "pos_embed"):
        return "Pos-Embed"
    if site == "logit":
        return "Logit"
    if site.startswith("attn."):
        suffix = site.split(".", 1)[1]
        return f"Attn {_SITE_WORDS.get(suffix, suffix.upper())}".strip()
    if site.startswith("mlp"):
        return "MLP"
    return site


def component_label(component_id):
    """Layer-first component label: 'blocks.0.attn.hook_z' -> 'L0 · Attn-Z', 'blocks.3.attn.hook_q.2' ->
    'L3 · Attn-Q h2', 'blocks.5.mlp.hook_post' -> 'L5 · MLP', 'hook_embed' -> 'Embed', 'logit' -> 'Logit'."""
    cid = str(component_id)
    if cid in ("hook_embed", "embed"):
        return "Embed"
    if cid in ("hook_pos_embed", "pos_embed"):
        return "Pos-Embed"
    if cid == "logit":
        return "Logit"
    if cid.startswith("ln_final"):
        return "LN-final"
    match = re.match(r"blocks\.(\d+)\.(attn|mlp)\.hook_(\w+?)(?:\.(\d+))?$", cid)
    if not match:
        return cid
    layer, module, site, head = match.groups()
    body = "MLP" if module == "mlp" else f"Attn-{_SITE_WORDS.get(site, site.upper())}"
    return f"L{layer} · {body}" + (f" h{head}" if head else "")


def _heat_rgba(value, vmax, dark, kind="div"):
    """(background, text) colour for a heatmap table cell. 'div' centres at 0, 'seq' runs 0..vmax."""
    ink = INK_DARK if dark else INK
    if value is None or (isinstance(value, float) and math.isnan(value)) or not vmax:
        return "transparent", ink
    palette = PALETTE_DARK if dark else PALETTE
    if kind == "seq":
        alpha, color = max(0.0, min(.85, value / vmax)), palette[2]
    else:
        alpha, color = min(.85, abs(value) / vmax), (palette[0] if value >= 0 else palette[3])
    text = "#ffffff" if (not dark and alpha > .55) else ink
    return _rgba(color, alpha), text


def _sig_count(n_sig, total, n_pos, n_neg, dark=False):
    """Header suffix ' (x/tot · +p −n)': significant cells, then how many of them are positive and
    negative, the signs in the cells' own heatmap colours (blue positive, red negative)."""
    palette = PALETTE_DARK if dark else PALETTE
    return html.Span([f" ({n_sig}/{total} · ", html.Span(f"+{n_pos}", style={"color": palette[0]}), " ",
                      html.Span(f"−{n_neg}", style={"color": palette[3]}), ")"], style={"fontWeight": "400"})


def rq1_regression_table(regression, dark=False, significant_only=False):
    """RQ1 regression as a heatmap-coloured, horizontally scrollable table.

    Rows are tasks; columns lead with the adjusted R² (how much of the behavioral change topology
    explains — the trustworthy headline under collinearity) and then one group per topology predictor,
    each with a sub-column per model size. Significant coefficients (|t| > 2) are sign-coloured, bold
    and starred; non-significant ones are shown muted and unshaded so the robust signal leads over raw
    magnitude. With `significant_only`, predictor columns are limited to those significant in at least
    one setting. Returns Dash html so cells can be individually colour-mapped."""
    cells, models = regression["cells"], regression["models"]
    tasks, all_predictors = regression["tasks"], regression["predictors"]
    if not cells or not models:
        return html.Div("No settings with feature tables for this threshold / ablation.", className="note")
    border = GRID_DARK if dark else GRID
    muted = MUTED_DARK if dark else MUTED

    def significant(t):
        return t is not None and not math.isnan(t) and abs(t) > 2

    # Denominator: settings with a fit. A constant behavioral score (adj R² undefined) has none, so
    # no predictor could ever be significant there.
    fitted = [cell for cell in cells.values()
              if cell.get("adj_r2") is not None and not math.isnan(cell["adj_r2"])]
    predictors = all_predictors
    if significant_only:
        kept = [p for p in all_predictors if any(significant(cell["t"].get(p)) for cell in fitted)]
        predictors = kept or all_predictors  # never blank the table if nothing clears |t| > 2
    coef_values = [abs(v) for cell in cells.values() for v in (cell["coef"].get(p) for p in predictors)
                   if v is not None and not math.isnan(v)]
    # Robust colour scale: a single ill-conditioned cell shouldn't wash every other cell to white,
    # so clamp the heatmap range to a high percentile rather than the raw maximum.
    vmax = max(float(np.percentile(coef_values, 98)) if coef_values else .3, .3)
    # Lead with adjusted R² (how much topology explains), then one group per predictor.
    groups = [("adjusted R²", "seq", None)] + [(p, "div", p) for p in predictors]

    base_td = {"padding": "3px 7px", "fontSize": "11px", "textAlign": "center",
               "whiteSpace": "nowrap", "border": f"1px solid {border}"}
    head_group = {**base_td, "fontFamily": SANS, "fontWeight": "600", "color": muted,
                  "borderBottom": f"2px solid {border}"}
    head_sub = {**base_td, "fontFamily": SANS, "color": muted}
    corner = {**base_td, "textAlign": "left", "fontWeight": "600", "color": muted}

    total, unfitted = len(fitted), len(cells) - len(fitted)
    head1 = [html.Th("Task", rowSpan=2, style=corner)]
    for label, kind, predictor in groups:
        if kind != "div":
            head1.append(html.Th(label, colSpan=len(models), style=head_group))
            continue
        signs = [cell["coef"][predictor] > 0 for cell in fitted if significant(cell["t"].get(predictor))]
        n_sig, n_pos = len(signs), sum(signs)
        n_fit = sum(not math.isnan(cell["coef"].get(predictor, float("nan"))) for cell in fitted)
        excluded = f"; {unfitted} with a constant score excluded" if unfitted else ""
        head1.append(html.Th([label, _sig_count(n_sig, total, n_pos, n_sig - n_pos, dark)],
                             colSpan=len(models), style=head_group,
                             title=f"{label}: |t| > 2 in {n_sig} of {total} fitted configurations "
                                   f"({n_pos} positive, {n_sig - n_pos} negative; kept in the fit in "
                                   f"{n_fit}{excluded})"))
    head2 = [html.Th(_size_label(m), style=head_sub) for _ in groups for m in models]

    missing_bg = _rgba(muted, .14)  # distinct tint for "no regression at all for this setting"
    dropped = {"aliased": ("·", "aliased — collinear with a kept predictor; read its effect from that one"),
               "constant": ("×", "constant (no variation) in this setting")}
    body = []
    for task in tasks:
        row = [html.Td(task, style={**base_td, "textAlign": "left", "fontWeight": "600"})]
        for _, kind, predictor in groups:
            for model in models:
                cell = cells.get((task, model))
                if cell is None:  # no data for this (task, size) at all
                    row.append(html.Td("", title="no data for this setting",
                                       style={**base_td, "backgroundColor": missing_bg}))
                    continue
                if kind == "seq":
                    value = cell["adj_r2"]
                    if value is None or math.isnan(value):  # constant response -> nothing to explain
                        row.append(html.Td("—", title="constant behavioral score — adj R² undefined",
                                           style={**base_td, "color": muted}))
                        continue
                    background, text_color = _heat_rgba(value, 1.0, dark, "seq")
                    row.append(html.Td(f"{value:.2f}", style={**base_td, "backgroundColor": background, "color": text_color}))
                    continue
                value, tstat = cell["coef"].get(predictor), cell["t"].get(predictor)
                if value is None or math.isnan(value):  # predictor dropped from this setting's fit
                    glyph, tip = dropped.get(cell.get("status", {}).get(predictor), ("", "not in this fit"))
                    row.append(html.Td(glyph, title=tip, style={**base_td, "color": muted}))
                    continue
                tip = f"t = {tstat:.1f}" if tstat is not None else None
                if significant(tstat):  # robust signal: sign-coloured, bold, starred
                    background, text_color = _heat_rgba(value, vmax, dark, "div")
                    row.append(html.Td(f"{value:.2f}{STAR}", title=tip, style={
                        **base_td, "backgroundColor": background, "color": text_color, "fontWeight": "700"}))
                else:  # not significant: unshaded + muted so it recedes behind the significant cells
                    row.append(html.Td(f"{value:.2f}", title=tip, style={**base_td, "color": muted}))
        body.append(html.Tr(row))

    table = html.Table([html.Thead([html.Tr(head1), html.Tr(head2)]), html.Tbody(body)],
                       style={"borderCollapse": "collapse", "fontFamily": SANS})
    survived = [c["rank"] for c in cells.values() if c.get("rank")]
    rank_note = (f" · typically {int(np.median(survived))}/{len(all_predictors)} predictors survive "
                 f"collinearity pruning" if survived else "")
    shown_note = (html.Span(f"showing {len(predictors)} of {len(all_predictors)} predictors significant "
                            "somewhere", title="toggle the control above to show all predictors")
                  if significant_only and len(predictors) < len(all_predictors)
                  else html.Span(f"{len(all_predictors)} predictors"))
    caption = html.Div([
        f"{regression['n_settings']} settings · adjusted R² leads, then standardized coefficients "
        f"(first-differenced unless noted){rank_note}. ",
        shown_note, " · ",
        html.Span(f"{STAR} = |t|>2 (bold, shaded); plain muted = not significant", title="significant"), " · ",
        html.Span("(x/tot · +p −n) in a header = significant in x of tot configurations, p positive and n negative",
                  title="tot = (task, size) settings with a fit; constant-score settings are excluded"), " · ",
        html.Span("· = aliased", title="collinear with a kept predictor — read its effect from that one"), " · ",
        html.Span("× = constant", title="no variation in this setting"), " · ",
        html.Span("shaded = no data", title="no regression for this setting"), " · ",
        html.Span("— adj R² = constant behavioral score", title="nothing to explain"),
    ], className="note")
    return html.Div([caption, html.Div(table, style={"overflowX": "auto", "maxWidth": "100%"})])


def _densities(values, subset, grid):
    """Gaussian kernel densities of `values` and of its `subset` on `grid`, with one bandwidth (Silverman,
    from `values`, so that it also exists for a subset of one). Each is scaled to its own peak of 1: heights
    compare within a curve, not between the two. Zero when every value lies off the grid."""
    spread = np.subtract(*np.percentile(values, [75, 25])) / 1.34
    scale = min(s for s in (values.std(ddof=1), spread, np.inf) if s > 0)
    width = .9 * scale * len(values) ** -.2 if np.isfinite(scale) else 0
    width = max(width, (grid[-1] - grid[0]) / 200)  # never narrower than the plot can draw

    def kernel_sum(sample):
        total = np.zeros(len(grid))
        for chunk in np.array_split(sample, len(sample) // 2000 + 1):
            total += np.exp(-.5 * ((grid[:, None] - chunk[None, :]) / width) ** 2).sum(axis=1)
        return total

    def scaled(sample):
        total = kernel_sum(sample)
        # A value on the grid adds about 1 at its position; less means only tails of values off the grid.
        return total / total.max() if total.max() > .5 else np.zeros(len(grid))

    return scaled(values), scaled(subset)


MIN_DENSITY_POINTS = 5  # with fewer coefficients only the summary columns are shown

_GRAPH_ALIASES = {"active_nodes": "Active components", "num_edges": "Number of edges", "density": "Edge density",
                  "admissible_density": "Edge density (admissible pairs)"}
_CENTRALITY_ALIASES = {"betweenness": "betweenness", "closeness_in": "in-closeness", "closeness_out": "out-closeness",
                       "in_strength": "in-strength", "out_strength": "out-strength", "pagerank": "PageRank"}
_SITE_ALIASES = {"attn.q": "attention queries", "attn.k": "attention keys", "attn.v": "attention values",
                 "attn.z": "attention outputs", "attn.rot_q": "rotary queries", "attn.rot_k": "rotary keys",
                 "mlp.post": "MLP activations", "hook_embed": "embedding"}


def predictor_alias(name):
    """Paper-ready predictor name: 'closeness_in (mean)' -> 'Mean in-closeness', 'hub churn: pagerank' ->
    'Hub turnover (PageRank)', 'hub comp: in_strength/attn.q' -> 'Hub share: attention queries (in-strength)'."""
    if name in _GRAPH_ALIASES:
        return _GRAPH_ALIASES[name]
    kind, separator, rest = name.partition(": ")
    if separator and kind == HUB_CHURN_PREFIX:
        return f"Hub turnover ({_CENTRALITY_ALIASES.get(rest, rest)})"
    if separator and kind == HUB_COMP_PREFIX:
        metric, _, site = rest.partition("/")
        return f"Hub share: {_SITE_ALIASES.get(site, site_label(site))} ({_CENTRALITY_ALIASES.get(metric, metric)})"
    metric, separator, stat = name.partition(" (")
    if separator and metric in _CENTRALITY_ALIASES:
        return f"{stat.rstrip(')').capitalize()} {_CENTRALITY_ALIASES[metric]}"
    return name


def _coefficient_limit(coefs):
    """Half-width of the symmetric coefficient axis: the central 98% of all coefficients, or less when
    a few extreme fits would otherwise squeeze every distribution into the middle."""
    central = np.percentile(np.abs(np.concatenate(coefs)), 98)
    widest = max(np.abs(np.percentile(values, [25, 75])).max() for values in coefs)
    return max(1.05 * float(min(central, 2.5 * widest) if widest else central), .1)


# (heading, right edge in px beyond the plot area) of the text columns; the last one is per row, not per group.
_COEFFICIENT_COLUMNS = (("mean", 50), ("SD", 95), ("median", 150), ("> 0", 195), ("fits", 245), ("significant in", 370))


def _coefficient_summary(values):
    """[mean, SD, median, % positive, n] of the coefficients, as text; dashes when there are none."""
    if not len(values):
        return ["–", "–", "–", "–", "0"]
    return [f"{values.mean():+.2f}", f"{values.std(ddof=1):.2f}" if len(values) > 1 else "–",
            f"{np.median(values):+.2f}", f"{100 * (values > 0).mean():.0f}%", f"{len(values)}"]


def coefficient_distributions(pooled, title, dark=False):
    """Ridgelines of the standardized coefficients, one row per predictor on a shared axis.

    `pooled` is rq.setting_coefficients / one entry of rq.topology_hub_coefficients. Each row overlays the
    distribution of all coefficients and that of the significant ones (|t| > SIGNIFICANT_T), with two lines
    of numbers in the matching colours. Every curve is scaled to the same peak height, so a few significant
    fits stay visible; their number is in the text columns, not in the height. Extreme coefficients fall outside the axis (_coefficient_limit); the numbers
    use all of them."""
    coefs = {name: values for name, values in pooled["coefs"].items() if len(values)}
    if not coefs:
        figure = empty(title, "No regression could be fitted for this selection")
        return apply_dark(figure) if dark else figure
    limit = _coefficient_limit(list(coefs.values()))
    grid = np.linspace(-limit, limit, 401)
    groups = (("all coefficients", PALETTE[0], .25), (f"significant (|t| > {SIGNIFICANT_T})", PALETTE[1], .4))
    curves = [([], []) for _ in groups]
    hover, hover_x = ([], [], []), np.linspace(-limit, limit, 25)
    figure, count, labels = go.Figure(), len(coefs), []

    def text(column, y, value, color, **kwargs):
        # Set together below: add_annotation validates all earlier ones again, half a minute in total.
        labels.append(dict(x=1, xref="paper", xshift=_COEFFICIENT_COLUMNS[column][1], y=y, yref="y", text=value,
                           showarrow=False, xanchor="right", font=dict(family=SANS, size=11, color=color), **kwargs))

    for index, (name, values) in enumerate(coefs.items()):
        y = count - 1 - index
        t = pooled["t"][name]
        chosen = np.abs(t) > SIGNIFICANT_T
        significant = values[chosen]
        if len(values) >= MIN_DENSITY_POINTS:
            for (xs, ys), height in zip(curves, _densities(values, significant, grid)):
                xs.extend([grid[0], *grid, grid[-1], None])
                ys.extend([y, *(y + .8 * height), y, None])
        summaries = [_coefficient_summary(values), _coefficient_summary(significant)]
        for summary, (_, color, _), offset in zip(summaries, groups, (.52, .16)):
            for column, value in enumerate(summary):
                text(column, y + offset, value, color)
        n, k = len(values), len(significant)
        text(5, y + .34, f"<b>{k} of {n}</b> ({100 * k / n:.0f}%)", INK)
        settings = pooled["settings"][name]
        reached = len({setting for setting, keep in zip(settings, chosen) if keep})
        row = [predictor_alias(name), name, *summaries[0], *summaries[1], int((significant > 0).sum()),
               int((significant < 0).sum()), reached, len(set(settings))]
        hover[0].extend(hover_x); hover[1].extend([y + .34] * len(hover_x)); hover[2].extend([row] * len(hover_x))
    for column, (heading, _) in enumerate(_COEFFICIENT_COLUMNS):
        text(column, count - .05, heading, MUTED, yanchor="bottom")
    figure.update_layout(annotations=labels)
    for (label, color, alpha), (x, y) in zip(groups, curves):
        figure.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=1.2, simplify=False),
                                    fill="toself", fillcolor=_rgba(color, alpha), name=label, hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=hover[0], y=hover[1], mode="markers", name="summary", showlegend=False, customdata=hover[2],
        marker=dict(size=14, opacity=0),
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                      "all: mean %{customdata[2]} ± %{customdata[3]} SD · median %{customdata[4]} · "
                      "%{customdata[5]} positive · %{customdata[6]} fits<br>"
                      "significant: mean %{customdata[7]} ± %{customdata[8]} SD · median %{customdata[9]} · "
                      "%{customdata[10]} positive · %{customdata[11]} fits "
                      "(%{customdata[12]} positive, %{customdata[13]} negative)<br>"
                      "significant at least once in %{customdata[14]} of %{customdata[15]} task × size settings"
                      "<extra></extra>"))
    figure.add_vline(x=0, line=dict(color=MUTED, width=1))
    _theme(figure, title)
    figure.update_xaxes(range=[-limit, limit], title_text="standardized coefficient")
    figure.update_yaxes(tickvals=[y + .2 for y in range(count)], range=[-.15, count + .4], showgrid=False,
                        ticktext=[predictor_alias(name) for name in reversed(coefs)])
    figure.update_layout(height=42 * count + 170, margin=dict(l=300, r=385, t=80, b=50),
                         legend=dict(orientation="h", x=0, y=1, yanchor="bottom"))
    return apply_dark(figure) if dark else figure


def coefficient_note(pooled, scope):
    """What the distributions pool, and which predictors have no coefficient at all."""
    left_out = [name for name, values in pooled["coefs"].items() if not len(values)]
    text = f"{pooled['n_fits']} fits from {pooled['n_settings']} task × size settings"
    if scope == "all":
        text += (f", pooled over {pooled['n_thresholds']} thresholds and {pooled['n_replacements']} replacements; "
                 "every fit counts once")
    text += ". "
    coefs = [values for values in pooled["coefs"].values() if len(values)]
    if coefs:
        outside = float((np.abs(np.concatenate(coefs)) > _coefficient_limit(coefs)).mean())
        text += (f"{100 * outside:.1f}% of the coefficients are too extreme for the axis and not drawn; "
                 "means, medians and percentages include them.")
    if any(len(values) < MIN_DENSITY_POINTS for values in coefs):
        text += f" Rows with fewer than {MIN_DENSITY_POINTS} fits show their numbers but no curve."
    if left_out:
        text += (" Never kept in a fit (constant, or collinear with another predictor), so not drawn: "
                 + ", ".join(predictor_alias(name) for name in left_out) + ".")
    return text


# One hue per topology metric in the equation view (mean and median of a metric share it). The
# palette's last entry equals the muted grey used for non-significant terms, so it is left out and
# the remaining hues are extended by a teal, a magenta and a coral.
TERM_PALETTE = (*PALETTE[:7], "#2a7f7f", "#b0457a", "#d1495b")
TERM_PALETTE_DARK = (*PALETTE_DARK[:7], "#5fb8b8", "#e07aaa", "#f07c8c")
EQUATION_LHS = {"difference": "Δ score", "ar1": "AR(1) residual of score", "none": "score"}


def _term_colors(predictors, dark=False, cells=None):
    """Stable metric -> colour map: predictors are already grouped by metric (order_predictors).
    With `cells`, only metrics kept in at least one fit get a hue (always-aliased ones never show)."""
    palette = TERM_PALETTE_DARK if dark else TERM_PALETTE
    if cells is not None:
        predictors = [p for p in predictors
                      if any(not math.isnan(c["coef"].get(p, float("nan"))) for c in cells.values())]
    bases = list(dict.fromkeys(p.partition(" (")[0] for p in predictors))
    return {base: palette[i % len(palette)] for i, base in enumerate(bases)}


def rq1_equations(regression, method="difference", dark=False):
    """RQ1 regression written out as one equation per (task, model size).

    Each term is `±coef · metric`, coloured by metric (mean and median of a metric share a hue) so
    the same predictor can be followed across equations; terms with |t| ≤ 2 are greyed out, and
    aliased/constant predictors (not in that setting's fit) are left out of the equation and listed
    in its tooltip. Terms keep the canonical predictor order so equations line up for comparison."""
    lhs = EQUATION_LHS.get(method, "score")
    return regression_equations(
        regression, lhs, dark=dark, legend_label="Metric colours: ",
        caption=f"{lhs} and every metric are prewhitened the same way and z-scored, so coefficients are "
                "standardized and comparable within and across equations (intercept ≈ 0, omitted). Hover a "
                "term for its t-statistic, an equation for the predictors left out of that fit.")


def regression_equations(regression, lhs, caption, dark=False, term_label=None, legend_label="Colours: ",
                         empty_message="No settings with feature tables for this threshold / ablation."):
    """A grid regression (cells keyed (task, model) with coef/t/status/adj_r2, as produced by
    rq.grid_system or rq._series_grid) written out as one equation per (task, model size).

    `term_label(predictor)` renders a predictor's name inside a term (default: the name itself);
    colours are keyed by the predictor's base name, so mean/median of one metric share a hue."""
    cells, models = regression["cells"], regression["models"]
    tasks, predictors = regression["tasks"], regression["predictors"]
    if not cells or not models:
        return html.Div(empty_message, className="note")
    term_label = term_label or (lambda predictor: predictor)
    ink, muted, border = (INK_DARK, MUTED_DARK, GRID_DARK) if dark else (INK, MUTED, GRID)
    colors = _term_colors(predictors, dark, cells)
    mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    legend = [html.Span(legend_label, style={"color": muted})]
    for base, color in colors.items():
        legend.append(html.Span([html.Span("■ ", style={"color": color}), term_label(base)],
                                style={"marginRight": "12px", "whiteSpace": "nowrap"}))
    legend.append(html.Span(["  ·  ", html.Span("grey", style={"color": muted, "opacity": .55}),
                             " = |t| ≤ 2 (not significant)"], style={"color": muted}))

    def term(predictor, value, tstat):
        significant = tstat is not None and not math.isnan(tstat) and abs(tstat) > 2
        sign = "+" if value >= 0 else "−"
        style = {"whiteSpace": "nowrap", "marginRight": "10px",
                 "color": colors[predictor.partition(" (")[0]] if significant else muted}
        style.update({"fontWeight": "700"} if significant else {"opacity": .5})
        return html.Span([html.Span(f"{sign} {abs(value):.2f}", style={"fontFamily": mono}),
                          f" · {term_label(predictor)}"],
                         title=f"{term_label(predictor)}: β = {value:+.3f}, t = {tstat:.1f}"
                               f"{'' if significant else ' (n.s.)'}", style=style)

    label_style = {"fontFamily": SANS, "fontSize": "12px", "fontWeight": "600", "color": muted,
                   "padding": "4px 8px 4px 0", "whiteSpace": "nowrap", "verticalAlign": "top"}
    r2_style = {**label_style, "textAlign": "right", "fontWeight": "400"}
    blocks = []
    for task in tasks:
        rows = []
        for model in models:
            cell = cells.get((task, model))
            if cell is None:
                continue
            r2 = cell.get("adj_r2")
            if r2 is None or math.isnan(r2):
                statuses = list(cell.get("status", {}).values())
                no_predictor = bool(statuses) and all(status == "constant" for status in statuses)
                body = html.Span("every predictor is constant in this setting — nothing to fit with"
                                 if no_predictor else "constant behavioral score — nothing to explain",
                                 style={"color": muted, "fontStyle": "italic"})
                r2_text, n_sig, n_kept = "—", 0, 0
            else:
                terms, left_out = [], []
                for predictor in predictors:
                    value = cell["coef"].get(predictor)
                    if value is None or math.isnan(value):
                        left_out.append(f"{term_label(predictor)} "
                                        f"({cell.get('status', {}).get(predictor, 'not in fit')})")
                        continue
                    terms.append(term(predictor, value, cell["t"].get(predictor)))
                n_kept = len(terms)
                n_sig = sum(1 for t in cell["t"].values() if t is not None and not math.isnan(t) and abs(t) > 2)
                body = html.Span([html.Span(f"{lhs} = ", style={"color": ink, "marginRight": "6px"}), *terms],
                                 title=("Left out: " + ", ".join(left_out)) if left_out else None)
                r2_text = f"R²adj {r2:.2f}"
            rows.append(html.Tr([
                html.Td(_size_label(model), style=label_style),
                html.Td(body, style={"padding": "4px 12px 4px 0", "lineHeight": "1.7",
                                     "fontSize": "12.5px", "fontFamily": SANS}),
                html.Td([html.Div(r2_text), html.Div(f"{n_sig}/{n_kept} sig", style={"fontSize": "11px"})],
                        style=r2_style)], style={"borderTop": f"1px solid {border}"}))
        blocks.append(html.Div([
            html.Div(task, style={"fontFamily": SERIF, "fontSize": "15px", "color": ink, "margin": "12px 0 4px"}),
            html.Table(html.Tbody(rows), style={"borderCollapse": "collapse", "width": "100%"})]))
    caption = html.Div(caption, className="note")
    return html.Div([caption, html.Div(legend, style={"fontFamily": SANS, "fontSize": "12px", "margin": "4px 0"}),
                     *blocks])


def _rho_text(entry):
    rho, p = entry.get("rho", float("nan")), entry.get("p", float("nan"))
    if rho != rho:
        return "ρ n/a"
    return f"ρ = {rho:+.2f} ({'p < 0.001' if p < .001 else f'p = {p:.3f}'})"


MEAN_NAME = "mean over tasks ± SD"
PERFORMANCE_BINS = 4  # bins of within-task performance, with equal numbers of fits, for the mean line


def _sd_band(x, mean, sd, color, alpha, **kwargs):
    """Shaded mean ± SD, one polygon per run of points where both are defined (gaps stay gaps)."""
    xs, ys, run = [], [], []
    for point in [*zip(x, mean, sd), (0, float("nan"), 0)]:
        if np.isfinite(point[1]) and np.isfinite(point[2]):
            run.append(point)
        elif run:
            xs.extend([p[0] for p in run] + [p[0] for p in reversed(run)] + [None])
            ys.extend([p[1] + p[2] for p in run] + [p[1] - p[2] for p in reversed(run)] + [None])
            run = []
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=0), fill="toself", fillcolor=_rgba(color, alpha),
                      showlegend=False, hoverinfo="skip", **kwargs)


def _mean_line(x, mean, sd, counts, unit, showlegend=False):
    """[band, line] of the mean over tasks ± SD; `counts` values of `unit` stand behind each point."""
    x, mean, sd = list(x), list(mean), list(sd)
    return [_sd_band(x, mean, sd, INK, .14, legendgroup="mean"),
            go.Scatter(x=x, y=mean, mode="lines+markers", name=MEAN_NAME, legendgroup="mean", showlegend=showlegend,
                       line=dict(color=INK, width=3), marker=dict(size=7, color=INK), customdata=list(zip(sd, counts)),
                       hovertemplate="mean over tasks<br>adj R² %{y:.2f} ± %{customdata[0]:.2f} SD<br>"
                                     f"%{{customdata[1]}} {unit}<extra></extra>")]


def threshold_spread(fits, score, method, replacement):
    """{(task, model): sample SD of the adjusted R² over graph thresholds} at one ablation, score and
    prewhitening, from the `fits` of rq.topology_hub_coefficients. Undefined fits are left out."""
    values = {}
    for fit in fits:
        if (fit["score"], fit["method"], fit["replacement"]) == (score, method, replacement) \
                and np.isfinite(fit["adj_r2"]):
            values.setdefault((fit["task"], fit["model"]), []).append(fit["adj_r2"])
    return {setting: float(np.std(v, ddof=1)) for setting, v in values.items() if len(v) > 1}


def rq1_fit_quality(fit, spread=None, dark=False):
    """Adjusted R² of the topology regression against model size and against final competence.

    One line per task across sizes (left: parameters, log axis; right: final behavioral score
    min-max scaled within the task). The dark line is the mean ± SD over tasks: per size on the left, per
    quarter of the fits ordered by performance on the right. One task at one size is a single fit: its SD is `spread`
    (threshold_spread), i.e. how much that fit varies over graph thresholds; None draws no SD.
    Per-task within-task Spearman ρ is in the hover/legend; the
    pooled stratified statistics are returned by rq.fit_quality and rendered as a note."""
    title = "RQ1 — is behavior better explained by topology in bigger / better models?"
    points = fit.get("points") or []
    if not points:
        figure = empty(title, "No settings with a defined adjusted R² for this threshold / ablation")
        return apply_dark(figure) if dark else figure
    frame = pd.DataFrame(points)
    colors = _task_colors(frame.task.unique())  # shared with fit_factor_grid so a task keeps its colour
    figure = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=.06,
                           subplot_titles=("vs model size", "vs final task performance"))
    for task, data in frame.groupby("task", sort=False):
        color = colors[task]
        stats = fit["per_task"].get(task, {})
        size_rho, perf_rho = stats.get("size_r2", {}).get("rho"), stats.get("perf_r2", {}).get("rho")
        name = (f"{task} (ρ size {size_rho:+.2f} · perf {perf_rho:+.2f})"
                if size_rho == size_rho and perf_rho == perf_rho and size_rho is not None else task)
        labels = [_size_label(m) for m in data.model]
        sds = [(spread or {}).get((task, model), float("nan")) for model in data.model]
        data = data.assign(sd=sds)
        tail = " ± %{customdata[1]:.2f} SD over thresholds" if spread else ""
        figure.add_trace(_sd_band(data.params_m, data.adj_r2, data.sd, color, .12, legendgroup=task), row=1, col=1)
        figure.add_trace(go.Scatter(
            x=data.params_m, y=data.adj_r2, mode="lines+markers", name=name, legendgroup=task,
            line=dict(color=color, width=1.6), marker=dict(size=7), text=labels,
            customdata=np.column_stack([data.final, data.sd]),
            hovertemplate=f"{task} · %{{text}}<br>adj R² %{{y:.2f}}{tail}<br>final score %{{customdata[0]:.3g}}"
                          "<extra></extra>"), row=1, col=1)
        ordered = data.sort_values("perf")
        figure.add_trace(go.Scatter(
            x=ordered.perf, y=ordered.adj_r2, mode="markers", name=name, legendgroup=task,
            showlegend=False, marker=dict(size=8, color=color, line=dict(width=0)),
            error_y=dict(type="data", array=ordered.sd.tolist(), color=_rgba(color, .5), thickness=1.2, width=2),
            text=[_size_label(m) for m in ordered.model], customdata=np.column_stack([ordered.final, ordered.sd]),
            hovertemplate=f"{task} · %{{text}}<br>adj R² %{{y:.2f}}{tail}<br>final score %{{customdata[0]:.3g}} "
                          "(%{x:.2f} of task range)<extra></extra>"), row=1, col=2)
    by_size = frame.groupby("params_m").adj_r2.agg(["mean", "std", "count"])
    figure.add_traces(_mean_line(by_size.index, by_size["mean"], by_size["std"], by_size["count"], "tasks", True),
                      rows=1, cols=1)
    ranked = frame.dropna(subset=["perf"])
    order = ranked.perf.rank(method="first") - 1
    bins = (order * PERFORMANCE_BINS // max(len(ranked), 1)).astype(int)
    by_perf = ranked.groupby(bins).agg(x=("perf", "mean"), mean=("adj_r2", "mean"), std=("adj_r2", "std"),
                                       count=("adj_r2", "count"))
    figure.add_traces(_mean_line(by_perf.x, by_perf["mean"], by_perf["std"], by_perf["count"], "task × size fits"),
                      rows=1, cols=2)
    sizes = frame.drop_duplicates("model").sort_values("params_m")
    figure.update_xaxes(type="log", title_text="model size (log scale)", tickvals=sizes.params_m.tolist(),
                        ticktext=[_size_label(m) for m in sizes.model], row=1, col=1)
    figure.update_xaxes(range=[-.05, 1.05], title_text="final score, min-max within task (1 = best size)",
                        row=1, col=2)
    figure.update_yaxes(title_text="adjusted R² (topology → behavior)", row=1, col=1)
    _theme(figure, title)
    figure.update_layout(height=440, legend=dict(orientation="h", y=-.22, x=0),
                         margin=dict(l=60, r=20, t=70, b=110))
    for annotation in figure.layout.annotations:  # subplot titles in the muted sans style
        annotation.font = dict(family=SANS, size=12, color=MUTED)
    return apply_dark(figure) if dark else figure


def rq1_fit_quality_note(fit):
    """One-line summary of the pooled within-task rank statistics for rq1_fit_quality."""
    if not fit.get("n"):
        return ""
    pooled, partial = fit["pooled"], fit.get("partial", {})
    parts = [f"{fit['n']} settings, within-task ranks pooled across tasks.",
             f"R² vs size: {_rho_text(pooled['size_r2'])}.",
             f"R² vs final performance: {_rho_text(pooled['perf_r2'])}.",
             f"Size vs performance: {_rho_text(pooled['size_perf'])}."]
    parts.append("Task bands and error bars: ± 1 SD of the same fit over all graph thresholds (undefined fits left out).")
    parts.append(f"Dark line and band: mean ± SD over tasks at each size (left) and over {PERFORMANCE_BINS} "
                 f"equally large groups of fits ordered by performance (right).")
    if partial:
        parts += [f"Partial — R² vs performance controlling for size: {_rho_text(partial['perf_r2_given_size'])};",
                  f"R² vs size controlling for performance: {_rho_text(partial['size_r2_given_perf'])}."]
    return " ".join(parts)


# One marker/dash pair per model size, so sizes stay distinguishable within a task's single colour.
_SIZE_SYMBOLS = ("circle", "square", "diamond", "triangle-up", "x", "star", "circle-open",
                 "square-open", "diamond-open", "triangle-up-open")
_SIZE_DASHES = ("solid", "dash", "dot", "dashdot", "longdash")


PREWHITEN_LABELS = {"difference": "first difference", "ar1": "AR(1) residual", "none": "raw levels"}


def rq1_best_configurations(best, score_labels):
    """Text list: the best-fitting replacement, threshold and score for each prewhitening mode."""
    if not best:
        return html.Span("No defined fits in any configuration.", className="note")
    items = []
    for method, label in PREWHITEN_LABELS.items():
        entry = best.get(method)
        if entry is None:
            items.append(html.Li([html.B(f"{label}: "), "no defined fit"]))
            continue
        items.append(html.Li([
            html.B(f"{label}: "), f"replacement {entry['replacement']} · threshold {entry['threshold']:g} · "
            f"score {score_labels.get(entry['score'], entry['score'])} — mean adjusted R² {entry['mean']:.2f} "
            f"(fit defined in {entry['fitted']:.0f} of {entry['n_settings']} settings)"]))
    return html.Div([html.B("Best overall configuration for each prewhiten mode"), html.Ul(items),
                     html.Span("Mean over all task × size settings, undefined fits counted as 0. Compare within "
                               "a mode only: raw levels share the training trend, which inflates R².", className="note")])


def rq1_threshold_fit(points, method="difference", best=None, dark=False):
    """Adjusted R² of the topology regression against the graph threshold.

    One line per (task, model size): colour = task, marker and dash = size. `best` (from
    rq.best_threshold) draws the line at the best average threshold. Undefined fits are left as gaps."""
    label = PREWHITEN_LABELS.get(method, method)
    title = f"RQ1 — topology fit across thresholds ({label})"
    frame = pd.DataFrame(points)
    if frame.empty or not np.isfinite(frame.adj_r2).any():
        figure = empty(title, "No settings with a defined adjusted R² for this ablation")
        return apply_dark(figure) if dark else figure
    # Skip the palette's slate blue: among this many lines it is indistinguishable from the first blue.
    palette = PALETTE[:4] + PALETTE[5:]
    colors = {task: palette[i % len(palette)] for i, task in enumerate(frame.task.unique())}
    params = {m: i for i, m in enumerate(sorted(frame.model.unique(), key=model_size_key))}
    figure = go.Figure()
    for (task, model), data in frame.groupby(["task", "model"], sort=False):
        slot, size = params[model], _size_label(model)
        figure.add_trace(go.Scatter(
            x=data.threshold, y=data.adj_r2, mode="lines+markers", name=size,
            legendgroup=task, legendgrouptitle=dict(text=task),
            line=dict(color=colors[task], width=1.5, dash=_SIZE_DASHES[slot % len(_SIZE_DASHES)]),
            marker=dict(size=7, color=colors[task], symbol=_SIZE_SYMBOLS[slot % len(_SIZE_SYMBOLS)]),
            customdata=np.column_stack([data.n, data.live * 100]),
            hovertemplate=f"{task} · {size}<br>threshold %{{x}}<br>adj R² %{{y:.2f}}<br>"
                          "n = %{customdata[0]:.0f} · non-empty networks %{customdata[1]:.0f}%<extra></extra>"))
    _theme(figure, title)
    if best is not None:
        figure.add_vline(x=best["threshold"], line=dict(color=INK, width=1.5, dash="dot"))
        figure.add_annotation(x=best["threshold"], y=1, yref="paper", yanchor="bottom", showarrow=False,
                              xanchor="right" if best["threshold"] > .8 else "left" if best["threshold"] < .2 else "center",
                              text=f"best threshold {best['threshold']:g} (mean adj R² {best['mean']:.2f})",
                              font=dict(family=SANS, size=12, color=INK))
    figure.update_xaxes(title_text="graph threshold")
    figure.update_yaxes(title_text="adjusted R² (topology → behavior)")
    # Horizontal grouped legend = one column per task; clicking toggles the whole task.
    figure.update_layout(height=820, margin=dict(l=60, r=20, t=72, b=300),
                         legend=dict(orientation="h", y=-.14, yanchor="top", x=0, groupclick="togglegroup"))
    return apply_dark(figure) if dark else figure


_FIT_FACTOR_TITLES = {"threshold": "vs graph threshold", "replacement": "vs ablation",
                      "task": "vs task", "score": "vs behavioural score"}


_ABLATION_WORDS = {"position-aligned-example-mean-v1": "position mean", "global-valid-position-mean-v1": "global mean"}


def ablation_label(replacement):
    """Tick label naming every part of an ablation, one per line, so that variants of a family stay apart:
    'mean/noising/global-valid-position-mean-v1' -> 'mean<br>noising<br>global mean'."""
    return "<br>".join(_ABLATION_WORDS.get(part, part) for part in str(replacement).split("/"))


# How a setting is drawn in the radar: dash = replacement, colour = threshold, marker = score. Dashes and
# markers are fixed per value, so a setting looks the same whatever else is listed.
_REPLACEMENT_DASHES = {
    "zero/noising": "solid", "mean/noising/global-valid-position-mean-v1": "dash",
    "mean/noising/position-aligned-example-mean-v1": "dot", "donor/noising/resample": "dashdot",
    "donor/noising/matched": "longdash", "donor/denoising/matched": "longdashdot"}
_SCORE_MARKERS = {"normp": "circle", "margin": "diamond-open", "accuracy": "square"}
_RADAR_FAINT = .16  # opacity of the settings outside the top


def _threshold_colors(thresholds, dark=False):
    """{threshold: hex} along viridis (ordered, safe for colour-vision deficiency), evenly spaced over the
    listed values. The highest threshold contrasts most with the page; the end that fades into it is cut."""
    ends = (.3, 1.0) if dark else (.85, 0.0)
    points = np.linspace(*ends, len(thresholds)) if len(thresholds) > 1 else [ends[1]]
    colors = sample_colorscale("Viridis", [float(p) for p in points], colortype="tuple")
    return {t: "#" + "".join(f"{round(255 * c):02x}" for c in color) for t, color in zip(thresholds, colors)}


def best_settings_radar(profiles, score_labels=None, top=10, split=False, dark=False):
    """Radar of rq.radar_profiles. Dash = replacement, colour = threshold, marker = score; the `top`
    outlines by area are opaque and thick, every other one is transparent and thin. With `split`, one panel
    per replacement on the same axes, so that outlines sharing a threshold colour do not overlap."""
    score_labels = score_labels or {}
    title = "Experimental settings compared (outward is better on every axis)"
    axes, rows = profiles["axes"], profiles["rows"]
    if not rows:
        figure = empty(title, "No configuration has this many checkpoints in every fit. Choose a lower minimum.")
        return apply_dark(figure) if dark else figure
    ink, muted, grid = (INK_DARK, MUTED_DARK, GRID_DARK) if dark else (INK, MUTED, GRID)
    thresholds = sorted({row["threshold"] for row in rows})
    colors = _threshold_colors(thresholds, dark)

    def fmt(value, axis):
        return "n/a" if math.isnan(value) else f"{value:.{axis['digits']}f}"

    def ablation(value):
        return ablation_label(value).replace("<br>", " · ")

    def dash(replacement):
        return _REPLACEMENT_DASHES.get(replacement, "solid")

    def marker(score):
        return _SCORE_MARKERS.get(score, "x")

    angles = [360 * i / len(axes) for i in range(len(axes))]
    labels = [f"<b>{a['name'].replace('threshold ', 'threshold<br>')}</b><br>{fmt(a['worst'], a)} → {fmt(a['best'], a)}"
              for a in axes]
    figure = go.Figure()
    order = list(_REPLACEMENT_DASHES)
    replacements = sorted({r["replacement"] for r in rows}, key=lambda v: (order.index(v) if v in order else 99, v))
    split = split and len(replacements) > 1
    panel = {value: f"polar{i + 1}" if split and i else "polar" for i, value in enumerate(replacements)}
    for index in reversed(range(len(rows))):  # best last, so it is drawn on top
        row, leading = rows[index], index < top
        score = score_labels.get(row["score"], row["score"]).split(" (")[0]  # the marker key has the full label
        name = f"{ablation(row['replacement'])} · {row['threshold']:.2f} · {score}"
        hover = [f"{a['name']}: {fmt(v, a)}" for a, v in zip(axes, row["values"])]
        color = _rgba(colors[row["threshold"]], 1 if leading else _RADAR_FAINT)
        figure.add_trace(go.Scatterpolar(
            r=[*row["radii"], row["radii"][0]], theta=[*angles, angles[0]], mode="lines+markers",
            text=[*hover, hover[0]], legendrank=index + 1, showlegend=leading, subplot=panel[row["replacement"]],
            name=f"{index + 1}. {name}  (area {row['area']:.0%}, mean R² {row['mean']:.2f})",
            line=dict(color=color, width=2.4 if leading else 1.2, dash=dash(row["replacement"])),
            marker=dict(color=color, size=9 if leading else 6, symbol=marker(row["score"]),
                        line=dict(color=color, width=2 if leading else 1)),
            hovertemplate=f"<b>{name}</b><br>#{index + 1} by area ({row['area']:.0%}) · mean R² {row['mean']:.2f}<br>%{{text}}<extra></extra>"))
    # Keys: empty traces, one legend per visual channel, and a stepped colour bar for the threshold.
    for value in replacements:
        figure.add_trace(go.Scatterpolar(r=[None], theta=[None], mode="lines", name=ablation(value), legend="legend2",
                                         line=dict(color=ink, width=2, dash=dash(value)), hoverinfo="skip"))
    for value in sorted({r["score"] for r in rows}, key=lambda v: (v != "normp", v)):
        figure.add_trace(go.Scatterpolar(r=[None], theta=[None], mode="markers", name=score_labels.get(value, value),
                                         legend="legend3", hoverinfo="skip",
                                         marker=dict(color=ink, size=9, symbol=marker(value), line=dict(width=2))))
    n = len(thresholds)
    steps = [[edge / n, colors[t]] for i, t in enumerate(thresholds) for edge in (i, i + 1)]
    small = dict(color=muted, size=12)
    figure.add_trace(go.Scatterpolar(
        r=[None], theta=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(color=[0], cmin=-.5, cmax=n - .5, colorscale=steps, showscale=True, colorbar=dict(
            orientation="h", x=.69, xanchor="left", y=.06, yanchor="bottom", len=.3, thickness=14, outlinewidth=0,
            tickvals=list(range(n)), ticktext=[f"{t:.2f}" for t in thresholds], tickangle=-60 if n > 12 else 0,
            tickfont=dict(size=11, color=ink), title=dict(text="Colour: threshold", side="top", font=small)))))
    _theme(figure, title)
    if dark:
        apply_dark(figure)

    def legend(y, text, **kwargs):
        return dict(x=.68, xanchor="left", y=y, yanchor="top", bgcolor="rgba(0,0,0,0)", font=dict(size=13, color=ink),
                    title=dict(text=text, font=small), **kwargs)

    height = 400 * math.ceil(len(replacements) / 2) + 160 if split else 700
    fixed = dict(itemclick=False, itemdoubleclick=False)  # keys describe the encoding; nothing to toggle
    figure.update_layout(
        height=height, margin=dict(l=20, r=20, t=100, b=60),
        legend=legend(1.04 if not split else 1.02, f"Top {min(top, len(rows))} by area (opaque); "
                                                   f"the other {max(0, len(rows) - top)} are transparent"),
        legend2=legend(.56 if not split else .62, "Line pattern: replacement", **fixed),
        legend3=legend(.29 if not split else .40, "Marker: behavioural score", **fixed))
    n_rows = math.ceil(len(replacements) / 2) if split else 1
    for i, value in enumerate(replacements if split else replacements[:1]):
        row, col = divmod(i, 2)
        x, y = ([.06 + .32 * col, .25 + .32 * col], [1 - (row + .88) / n_rows, 1 - (row + .16) / n_rows]) if split \
            else ([.07, .59], [0, 1])
        size = 10 if split else 12
        figure.update_layout({panel[value]: dict(
            domain=dict(x=x, y=y), bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(range=[0, 1.02], tickvals=[.2, .4, .6, .8, 1], showticklabels=False, ticks="",
                            showline=False, gridcolor=grid),
            angularaxis=dict(tickvals=angles, ticktext=labels, direction="clockwise", rotation=90,
                             gridcolor=grid, linecolor=grid, tickfont=dict(size=size, color=ink)))})
        if split:
            figure.add_annotation(text=f"<b>{ablation(value)}</b>", x=sum(x) / 2, y=1 - (row + .04) / n_rows, xref="paper",
                                  yref="paper", xanchor="center", yanchor="bottom", showarrow=False,
                                  font=dict(size=14, color=ink))
    return figure


def best_settings_table(best, score_labels=None, top=10, dark=False):
    """The `top` rows of rq.supported_configurations as a table: what was set, how well the combined fit
    explains the score, how many checkpoints support it, and the fit per task. Only the R² cells are
    shaded, on one 0-1 scale; only the first row is emphasised."""
    score_labels = score_labels or {}
    rows, tasks = best["rows"][:top], best["tasks"]
    if not rows:
        return html.Div("No configuration has a defined fit with this many checkpoints in every task and "
                        "model size. Choose a lower minimum.", className="note")
    border, muted = (GRID_DARK, MUTED_DARK) if dark else (GRID, MUTED)
    accent = (PALETTE_DARK if dark else PALETTE)[0]
    base = {"padding": "8px 14px", "fontSize": "13px", "whiteSpace": "nowrap", "textAlign": "left",
            "borderBottom": f"1px solid {border}"}
    number = {**base, "textAlign": "right", "fontVariantNumeric": "tabular-nums"}
    center = {**number, "textAlign": "center"}
    head = {"color": muted, "fontWeight": "600", "fontSize": "12px"}
    group = {**center, **head, "borderBottom": "none", "paddingBottom": "0"}
    split = {"borderLeft": f"1px solid {border}"}

    def ablation(value):
        return ablation_label(value).replace("<br>", " · ")

    def r2_cell(value, title, style=None, suffix=None):
        background, color = _heat_rgba(value, 1.0, dark, "seq")
        if not dark and value < .8:
            color = INK  # white is hard to read on the mid greens, where most of these values lie
        return html.Td([f"{value:.2f}", suffix], title=title,
                       style={**center, "backgroundColor": background, "color": color, **(style or {})})

    header = [html.Tr([html.Th("", style=group), html.Th("Experimental setting", colSpan=3, style=group),
                       html.Th("Fit", style={**group, **split}),
                       html.Th("Checkpoints per fit", colSpan=2, style={**group, **split}),
                       html.Th("Adjusted R² by task (mean over sizes)", colSpan=len(tasks), style={**group, **split})]),
              html.Tr([html.Th("#", style={**base, **head}), html.Th("Replacement", style={**base, **head}),
                       html.Th("Threshold", style={**number, **head}), html.Th("Behavioural score", style={**base, **head}),
                       html.Th("Mean adj. R² ± SD", style={**center, **head, **split}),
                       html.Th("Fewest", style={**number, **head, **split}), html.Th("Median", style={**number, **head}),
                       *[html.Th(task.replace("_", " "), style={**center, **head, **(split if i == 0 else {})})
                         for i, task in enumerate(tasks)]])]
    body = []
    for rank, row in enumerate(rows, 1):
        strong = {"fontWeight": "700"} if rank == 1 else {}
        mark = {"borderLeft": f"4px solid {accent if rank == 1 else 'transparent'}"}
        sd = html.Span(f" ± {row['sd']:.2f}", style={"fontWeight": "400", "fontSize": "11px"})
        body.append(html.Tr([
            html.Td(str(rank), style={**base, **strong, **mark}),
            html.Td(ablation(row["replacement"]), title=row["replacement"], style={**base, **strong}),
            html.Td(f"{row['threshold']:.2f}", style={**number, **strong}),
            html.Td(score_labels.get(row["score"], row["score"]), style={**base, **strong}),
            r2_cell(row["mean"], f"mean {row['mean']:.3f}, SD {row['sd']:.3f} over {best['n_settings']} settings",
                    {**strong, **split}, sd),
            html.Td(str(row["min_n"]), style={**number, **strong, **split}),
            html.Td(f"{row['median_n']:.0f}", style={**number, **strong}),
            *[r2_cell(row["tasks"][task], f"{task}: mean adj R² {row['tasks'][task]:.3f} over model sizes",
                      split if i == 0 else None) for i, task in enumerate(tasks)]]))
    first = rows[0]
    lead = html.P([html.B("Highest mean R²: "), f"{ablation(first['replacement'])}, threshold {first['threshold']:.2f}, "
                   f"{score_labels.get(first['score'], first['score'])}. Mean adjusted R² {first['mean']:.2f}, "
                   f"with at least {first['min_n']} checkpoints in every fit."], style={"margin": "8px 0", "fontSize": "15px"})
    table = html.Table([html.Thead(header), html.Tbody(body)],
                       style={"borderCollapse": "collapse", "fontFamily": SANS})
    return html.Div([lead, html.Div(table, style={"overflowX": "auto", "maxWidth": "100%"})])


def _sd_bars(sds):
    return dict(type="data", array=list(sds), color=MUTED, thickness=1.2, width=2)


def _fit_box(cells, task, color, **kwargs):
    """Box per (x, {model: adj R²}) of `cells`; dashed diamond = mean ± SD, points = outliers only."""
    rows = [(x, value, _size_label(model)) for x, cell in cells for model, value in cell.items()]
    return go.Box(x=[r[0] for r in rows], y=[r[1] for r in rows], text=[r[2] for r in rows], name=task,
                  legendgroup=task, showlegend=False, boxpoints="outliers", boxmean="sd",
                  line=dict(color=color, width=1.3), fillcolor=_rgba(color, .3), marker=dict(size=4, color=color),
                  **kwargs)


def fit_factor_grid(summaries, score_labels=None, dark=False):
    """Adjusted R² of the combined fit against each sweep factor: threshold, ablation, task, score —
    one line/box per task (same colours as the size/performance plot). Each 2x2 panel holds the other
    knobs at the selected setting. Task lines show the mean ± SD over model sizes; boxes show the
    distribution over model sizes, with the mean ± SD as a dashed diamond. Each panel has its own y range. The dark mean line
    (every panel but "vs task") shows the mean ± SD of the task means. Answers where the combined fit best explains capability."""
    score_labels = score_labels or {}
    factors = ("threshold", "replacement", "task", "score")

    def fmt(factor, value):
        if factor == "threshold":
            return f"{value:g}"
        if factor == "score":
            return score_labels.get(value, value)
        if factor == "replacement":
            return ablation_label(value)
        return str(value)

    if not any(summaries.get(f, {}).get("labels") for f in factors):
        figure = empty("Combined fit — adjusted R² by factor", "No defined fits yet")
        return apply_dark(figure) if dark else figure
    all_tasks = sorted({task for f in factors for task in summaries.get(f, {}).get("tasks", [])}, key=task_key)
    colors = _task_colors(all_tasks)  # light palette; apply_dark remaps at the end like the other plots
    figure = make_subplots(rows=2, cols=2, vertical_spacing=.16, horizontal_spacing=.09,
                           subplot_titles=[_FIT_FACTOR_TITLES[f] for f in factors])
    legended = set()
    for index, factor in enumerate(factors):
        row, col = index // 2 + 1, index % 2 + 1
        summary = summaries.get(factor, {})
        labels = summary.get("labels") or []
        if not labels:
            continue
        text = [fmt(factor, value) for value in labels]
        tasks = summary["tasks"]
        if factor == "task":  # one box per task, each in its own colour
            for position, task in enumerate(labels):
                figure.add_trace(_fit_box([(task, summary["values"][task][position])], task, colors[task],
                                          offsetgroup="all", width=.45),  # one shared slot: centred on the label
                                 row=row, col=col)
            continue
        for task in tasks:
            show = task not in legended
            legended.add(task)
            values, sds = summary["by_task"][task], summary["sd"][task]
            tail = "<br>mean adj R² %{y:.2f} ± %{customdata:.2f} SD over sizes<extra></extra>"
            if factor == "threshold":
                figure.add_trace(_sd_band(labels, values, sds, colors[task], .1, legendgroup=task), row=row, col=col)
                figure.add_trace(go.Scatter(x=labels, y=values, mode="lines+markers", customdata=sds,
                    name=task, legendgroup=task, showlegend=show, line=dict(color=colors[task], width=1.6),
                    marker=dict(size=5), hovertemplate=f"{task}<br>threshold %{{x}}" + tail), row=row, col=col)
            else:  # numeric positions, so the mean segments below can span each group of boxes
                figure.add_trace(_fit_box(enumerate(summary["values"][task]), task, colors[task],
                                          offsetgroup=task), row=row, col=col)
        counts = [sum(np.isfinite(summary["by_task"][t][i]) for t in tasks) for i in range(len(labels))]
        show = "mean" not in legended
        legended.add("mean")
        if factor == "threshold":
            traces = _mean_line(labels, summary["mean"], summary["mean_sd"], counts, "tasks", show)
        else:  # categories have no order to connect: one segment and band across each group of boxes
            def spread(values):
                return [v for value in values for v in (value, value, value, float("nan"))]
            x = [v for i in range(len(labels)) for v in (i - .42, i, i + .42, i + .5)]
            traces = _mean_line(x, spread(summary["mean"]), spread(summary["mean_sd"]), spread(counts), "tasks", show)
            traces[1].update(mode="lines")
            figure.update_xaxes(tickvals=list(range(len(labels))), ticktext=text, range=[-.5, len(labels) - .5],
                                tickfont_size=10, showgrid=False, row=row, col=col)
        figure.add_traces(traces, rows=row, cols=col)
    figure.update_yaxes(title_text="mean adj R²", col=1)
    _theme(figure, "Combined fit — adjusted R² by factor (mean ± SD)")
    figure.update_layout(height=900, boxmode="group", boxgap=.16, boxgroupgap=.15, margin=dict(l=55, r=20, t=96, b=92),
                         legend=dict(orientation="h", y=-.12, x=0, groupclick="togglegroup"))
    for annotation in figure.layout.annotations:
        if annotation.text in _FIT_FACTOR_TITLES.values():
            annotation.font = dict(family=SANS, size=12, color=MUTED)
    return apply_dark(figure) if dark else figure


def _sd_range(values, sds):
    """x range holding every bar and its ± SD, but never wider than 10x the largest bar, so that one
    unstable SD cannot flatten the bars; an error bar that reaches the edge continues beyond it."""
    values, sds = np.asarray(values, float), np.nan_to_num(np.asarray(sds, float))
    cap = 10 * np.abs(values).max()
    low, high = max(min(0, (values - sds).min()), -cap), min(max(0, (values + sds).max()), cap)
    pad = .04 * (high - low) or .01
    return [low - pad, high + pad]


def explained_variance_overall(contrib, dark=False, top=24):
    """Overall contribution to explained variance per coefficient (Pratt: standardized beta * corr with
    the score, summing to R²), averaged over settings, ± SD over settings. Answers which coefficients explain most variance."""
    items = contrib["overall"][:top]
    if not items:
        figure = empty("Contribution to explained variance", "No fits for this selection.")
        return apply_dark(figure) if dark else figure
    names = [name for name, _ in items][::-1]
    values = [value for _, value in items][::-1]
    colors = [PALETTE[0] if value >= 0 else PALETTE[3] for value in values]
    sds = [contrib["overall_sd"][name] for name in names]
    figure = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors, customdata=sds,
        error_x=_sd_bars(sds),
        hovertemplate="%{y}<br>mean contribution to R² %{x:+.3f} ± %{customdata:.3f} SD<extra></extra>"))
    _theme(figure, "Contribution to explained variance (overall, mean ± SD over settings)")
    figure.update_xaxes(range=_sd_range(values, sds), title_text="mean  β · corr(predictor, score)   (contributions sum to R²)")
    figure.update_layout(height=max(360, 22 * len(names) + 130), margin=dict(l=210, r=20, t=80, b=56))
    return apply_dark(figure) if dark else figure


# Families of the per-setting plot, in stacking order: one hue each, one shade per member.
_SHARE_FAMILIES = ("Graph size and centrality", "Hub turnover",
                   *(f"Hub share: {alias}" for alias in _SITE_ALIASES.values()))
_SHARE_HUES = (.60, .13, .02, .33, .77, .91, .45, .07, .53, .24)
_SHARE_REST = "not significant (all others)"
_SHARE_LABEL_MIN = .055  # smallest share of a bar with room for its label


def _share_family(name):
    """(family, short name within it) of a predictor: ('Hub share: attention keys', 'in-strength')."""
    alias = predictor_alias(name)
    if name.startswith((f"{HUB_COMP_PREFIX}: ", f"{HUB_CHURN_PREFIX}: ")):
        family, _, member = alias.rpartition(" (")
        return family, member.rstrip(")")
    return _SHARE_FAMILIES[0], alias


def _share_label(name):
    """Label that fits inside a bar: 'K in-closeness' (hub share), 'turnover PageRank', 'med. out-strength'."""
    family, member = _share_family(name)
    if family == _SHARE_FAMILIES[0]:
        return {"active_nodes": "components", "num_edges": "edges"}.get(name, member.replace("Median", "med.").replace("Mean", "mean"))
    if name.startswith(f"{HUB_CHURN_PREFIX}: "):
        return f"turnover {member.replace('closeness', 'close.').replace('strength', 'str.')}"
    return f"{site_label(name.partition('/')[2]).replace('Attn ', '').replace('Embed', 'Emb.')} {member}"


def _share_colors(predictors, dark=False):
    """{predictor: colour}: hue = family, lightness = member. Computed over all members the family can
    have, so a predictor keeps its colour whatever the selection."""
    members = {_SHARE_FAMILIES[0]: [*_GRAPH_ALIASES, *(f"{m} ({s})" for m in _CENTRALITY_ALIASES for s in ("mean", "median"))]}
    low, high = (.42, .82) if dark else (.30, .74)
    colors = {}
    for name in predictors:
        family, _ = _share_family(name)
        if family in members:
            order = members[family]
            index = order.index(name) if name in order else 0
        else:
            order = list(_CENTRALITY_ALIASES)
            metric = name.partition(": ")[2].partition("/")[0]
            index = order.index(metric) if metric in order else 0
        hue = _SHARE_HUES[_SHARE_FAMILIES.index(family)] if family in _SHARE_FAMILIES else 0
        lightness = low + (high - low) * index / (len(order) - 1)
        rgb = colorsys.hls_to_rgb(hue, lightness, .55)
        colors[name] = "#%02x%02x%02x" % tuple(round(255 * v) for v in rgb)
    return colors


def explained_variance_grid(data, dark=False):
    """One row per task, one stacked bar per model size: 100% is the variance explained by that fit (R²),
    split over its significant predictors, with all the others together in grey on top. `data` is
    rq.explained_shares. Colours are the same in every bar; the adjusted R² is above each bar."""
    tasks = [task for task in data["tasks"] if any(key[0] == task for key in data["settings"])]
    models, settings = data["models"], data["settings"]
    if not tasks:
        figure = empty("Explained variance per setting", "No fits for this selection.")
        return apply_dark(figure) if dark else figure
    family = lambda name: _share_family(name)[0]
    order = [f for f in _SHARE_FAMILIES if any(family(p) == f for p in data["predictors"])]
    predictors = sorted(data["predictors"], key=lambda p: order.index(family(p)) if family(p) in order else len(order))
    colors = _share_colors(predictors, dark)
    labels = [_size_label(model) for model in models]
    figure = make_subplots(rows=len(tasks), cols=1, row_titles=list(tasks), shared_xaxes=False,
                           vertical_spacing=min(.035, .5 / len(tasks)))
    figure.update_annotations(font=dict(family=SANS, size=12))
    surface = "#1b1813" if dark else "#ffffff"
    listed = set()
    for group in order:  # family headings of the legend: entries without a mark
        first = next(i for i, name in enumerate(predictors) if family(name) == group)
        figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="rgba(0,0,0,0)"),
                                    name=f"<b>{group}</b>", legendgroup=group, legendrank=1000 + 2 * first,
                                    hoverinfo="skip"), row=1, col=1)
    for row, task in enumerate(tasks, 1):
        cells = [settings.get((task, model)) for model in models]
        for name in predictors:
            shares = [cell["shares"].get(name) if cell else None for cell in cells]
            if not any(share is not None for share in shares):
                continue
            red, green, blue = (v / 255 for v in _hex_rgb(colors[name]))
            figure.add_trace(go.Bar(
                x=labels, y=[None if share is None else 100 * share for share in shares], name=_share_family(name)[1],
                legendgroup=name, legendrank=1001 + 2 * predictors.index(name), showlegend=name not in listed,
                marker=dict(color=colors[name], line=dict(color=surface, width=1)),
                text=[_share_label(name) if share is not None and share >= _SHARE_LABEL_MIN else "" for share in shares],
                textposition="inside", insidetextanchor="middle", textangle=0, constraintext="none",
                textfont=dict(size=8.5, color="#ffffff" if .299 * red + .587 * green + .114 * blue < .55 else "#111111"),
                customdata=[[cell["coef"][name], cell["t"][name], share * cell["r2"]] if share is not None else [None] * 3
                            for cell, share in zip(cells, shares)],
                hovertemplate=f"<b>{predictor_alias(name)}</b><br>{task} · %{{x}}<br>%{{y:.1f}}% of the explained variance"
                              "<br>= %{customdata[2]:.3f} of R²<br>β %{customdata[0]:+.2f} · t %{customdata[1]:+.1f}"
                              "<extra></extra>"), row=row, col=1)
            listed.add(name)
        figure.add_trace(go.Bar(
            x=labels, y=[None if cell is None else 100 * cell["rest"] for cell in cells], name=_SHARE_REST,
            legendgroup=_SHARE_REST, legendrank=1, showlegend=row == 1,
            marker=dict(color="#4a443a" if dark else "#d8d2c6", line=dict(color=surface, width=1)),
            customdata=[None if cell is None else cell["n_kept"] - len(cell["shares"]) for cell in cells],
            hovertemplate=f"{task} · %{{x}}<br>%{{customdata}} non-significant predictors together: "
                          "%{y:.1f}%<extra></extra>"), row=row, col=1)
        figure.add_trace(go.Scatter(
            x=labels, y=[101 if cell else 50 for cell in cells], mode="text", showlegend=False, hoverinfo="skip",
            text=[f"{cell['adj_r2']:.2f}" if cell else "no fit" for cell in cells], textposition="top center",
            textfont=dict(size=10, color=MUTED), cliponaxis=False), row=row, col=1)
    _theme(figure, "Share of the explained variance per setting  (row = task · bar = model size · number = adjusted R²)")
    figure.update_xaxes(type="category", categoryorder="array", categoryarray=labels, showgrid=False)
    figure.update_yaxes(range=[0, 109], tickvals=[0, 25, 50, 75, 100],
                         ticktext=["0%", "25%", "50%", "75%", "100%"])
    figure.update_yaxes(title_text="share of R²", title_font_size=11)
    figure.update_layout(barmode="stack", bargap=.12, height=max(480, 340 * len(tasks) + 130, 19 * (len(predictors) + len(order)) + 160),
                         margin=dict(l=60, r=60, t=80, b=40),
                         legend=dict(traceorder="normal", tracegroupgap=0, groupclick="togglegroup", x=1.05, y=1,
                                     font=dict(size=10)))
    return apply_dark(figure) if dark else figure


def significant_overlap_heatmaps(overlap, dark=False):
    """Two lower-triangular heatmaps of the mean Jaccard similarity between the sets of significant
    predictors: task x task (left) and size x size (right), on one colour scale. From rq.significant_overlap."""
    panels = [("tasks (same size, mean over sizes)", overlap["task"], list(overlap["task"]["labels"]), "sizes"),
              ("sizes (same task, mean over tasks)", overlap["model"],
               [_size_label(model) for model in overlap["model"]["labels"]], "tasks")]
    values = np.concatenate([panel["matrix"][np.isfinite(panel["matrix"])] for _, panel, _, _ in panels])
    if not len(values):
        figure = empty("Overlap of significant coefficients", "No pair of settings with significant coefficients.")
        return apply_dark(figure) if dark else figure
    figure = make_subplots(rows=1, cols=2, subplot_titles=[title for title, *_ in panels], horizontal_spacing=.12,
                           column_widths=[.42, .58])
    for column, (_, panel, labels, unit) in enumerate(panels, 1):
        matrix = np.where(np.tri(len(labels), k=-1, dtype=bool), panel["matrix"], np.nan)[1:, :-1]
        extra = np.dstack([panel[name][1:, :-1] for name in ("sd", "chance", "shared", "n")])
        figure.add_trace(go.Heatmap(
            z=matrix, x=labels[:-1], y=labels[1:], customdata=extra, coloraxis="coloraxis", xgap=2, ygap=2,
            hoverongaps=False, text=[["" if np.isnan(v) else f"{v:.2f}" for v in line] for line in matrix],
            texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="%{y} ↔ %{x}<br>Jaccard %{z:.3f} ± %{customdata[0]:.3f} SD<br>by chance %{customdata[1]:.3f}"
                          "<br>%{customdata[2]:.1f} predictors in common on average<br>"
                          f"%{{customdata[3]}} {unit} compared<extra></extra>"), row=1, col=column)
    _theme(figure, "Overlap of the significant coefficients  (Jaccard similarity)")
    figure.update_xaxes(type="category", showgrid=False)
    figure.update_yaxes(type="category", showgrid=False, autorange="reversed")
    figure.update_annotations(font=dict(family=SANS, size=12))
    scale = _DARK_SCALES["Blues"] if dark else "Blues"
    figure.update_layout(height=480, margin=dict(l=130, r=20, t=100, b=60),
                         coloraxis=dict(colorscale=scale, cmin=0, cmax=max(.1, float(values.max())),
                                        colorbar=dict(title="Jaccard", thickness=12)))
    return apply_dark(figure) if dark else figure


def shared_sets_table(shared, dark=False):
    """The sets of 1, 2, 3, ... predictors that are significant together in the most settings, as text.
    From rq.shared_sets."""
    if not shared["rows"]:
        return html.Div("No coefficient is significant in two settings or more.", className="note")
    muted = {"color": MUTED_DARK if dark else MUTED}
    cell = {"verticalAlign": "top", "textAlign": "left", "padding": "8px 12px 8px 0", "whiteSpace": "normal"}

    def where(settings):
        by_task = {}
        for task, model in settings:
            by_task.setdefault(task, []).append(_size_label(model))
        return " · ".join(f"{task}: {', '.join(sizes)}" for task, sizes in by_task.items())

    def entry(item):
        members = []
        for name in item["predictors"]:
            positive, negative = item["signs"][name]
            members += [html.Strong(predictor_alias(name)), html.Span(f" ({positive}+ / {negative}−)", style=muted), " ; "]
        return html.Div([html.Div(members[:-1]), html.Div(where(item["settings"]), style={**muted, "fontSize": "0.9em"})],
                        style={"marginBottom": "8px"})

    rows = []
    for row in shared["rows"]:
        hidden = row["n_sets"] - len(row["sets"])
        rows.append(html.Tr([
            html.Td(row["size"], style=cell),
            html.Td([entry(item) for item in row["sets"]]
                    + ([html.Div(f"and {hidden} more equally frequent", style=muted)] if hidden else []), style=cell),
            html.Td(html.Strong(f"{row['support']} of {shared['n']}"), style={**cell, "whiteSpace": "nowrap"}),
            html.Td(f"{row['chance']:.1f} (p = {row['p']:.2f})", style={**cell, "whiteSpace": "nowrap"})]))
    heads = ("Set size", "Coefficients significant together (signs of β) and where", "Settings", "Best set by chance")
    return html.Table([html.Thead(html.Tr([html.Th(head, style=cell) for head in heads])), html.Tbody(rows)],
                      className="rq-table", style={"width": "100%"})


def significant_overlap_note(overlap):
    """Mean similarity between tasks and between sizes, next to what random sets of the same sizes give."""
    parts = []
    for axis, label in (("task", "Between tasks"), ("model", "Between sizes")):
        panel = overlap[axis]
        pairs = np.isfinite(panel["matrix"]) & np.tri(len(panel["labels"]), k=-1, dtype=bool)
        if pairs.any():
            weights = panel["n"][pairs]
            parts.append(f"{label}: mean Jaccard {np.average(panel['matrix'][pairs], weights=weights):.3f}, "
                         f"{np.average(panel['chance'][pairs], weights=weights):.3f} expected by chance.")
    return " ".join(parts)


def _component_stat_rows(metrics):
    """Trend-grid rows with the mean and the median over components of one centrality in the same plot:
    mean solid, median dashed. A metric without its counterpart keeps its own row."""
    rows, done = [], set()
    for metric in metrics:
        if metric in done:
            continue
        base, _, stat = metric.rpartition(" (")
        pair = [f"{base} (mean)", f"{base} (median)"]
        if stat in ("mean)", "median)") and all(name in metrics for name in pair):
            # Only the mean over sizes of each statistic: a median over sizes too would be a 4th summary line.
            rows.append((base, list(zip(pair, ("solid", "dash"))), ("mean",)))
            done.update(pair)
        else:
            rows.append((metric, [(metric, "dash" if stat == "median)" else "solid")], ("mean", "median")))
    return rows


def topology_trend_grid(trends, dark=False, log_x=True, title=None, stats="separate", rows=None, median_dash="dot"):
    """Small multiples: rows = metric, columns = task; one line per model size per cell, showing that
    metric's trajectory over training, plus the mean ± SD and the median over sizes at the checkpoints they
    share. A single line is one experimental setting, so it has no SD. Shared by RQ1 topology trends and the RQ2 churn/persistence grids.

    `stats="together"` puts the mean and median over components of one centrality in the same plot.
    `rows` overrides the layout: [(row title, [(metric, dash)], summaries over sizes to draw)]."""
    title = title or "RQ1 — topology metric trajectories  (row = metric · column = task · line = model size)"
    metrics, tasks, series = trends["metrics"], trends["tasks"], trends["series"]
    if not metrics or not tasks:
        figure = empty(title.split("  ")[0], "No settings with feature tables for this threshold / ablation.")
        return apply_dark(figure) if dark else figure
    if rows is None and stats == "together" and "out_strength (median)" in metrics \
            and "in_strength (mean)" in metrics and "out_strength (mean)" not in metrics:
        # Left out of the metrics as a duplicate (rq.DUPLICATE_METRICS), but here the median needs its pair.
        at = metrics.index("out_strength (median)")
        metrics = [*metrics[:at], "out_strength (mean)", *metrics[at:]]
        series = {**series, **{("out_strength (mean)", task): series[("in_strength (mean)", task)]
                               for task in tasks if ("in_strength (mean)", task) in series}}
    if rows is None:
        rows = (_component_stat_rows(metrics) if stats == "together"
                else [(metric, [(metric, "solid")], ("mean", "median")) for metric in metrics])
    models = sorted({entry["model"] for entries in series.values() for entry in entries}, key=model_size_key)
    colors = {model: _line_color(index) for index, model in enumerate(models)}  # apply_dark maps them
    figure = make_subplots(rows=len(rows), cols=len(tasks), shared_xaxes=True,
                           column_titles=list(tasks), row_titles=[name for name, _, _ in rows],
                           vertical_spacing=min(.03, .9 / len(rows)), horizontal_spacing=.035)
    seen = set()

    def first(key):
        """Whether `key` still needs its legend entry."""
        return key not in seen and not seen.add(key)

    if any(dash == "dash" for _, lines, _ in rows for _, dash in lines):
        for name, dash in (("mean over components", "solid"), ("median over components", "dash")):
            figure.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, hoverinfo="skip",
                                        legendgroup=name, legendrank=800, line=dict(color=MUTED, width=1.6, dash=dash)), row=1, col=1)
    for row_index, (_, lines, summaries) in enumerate(rows, 1):
        for col_index, task in enumerate(tasks, 1):
            for metric, dash in lines:
                entries = series.get((metric, task), [])
                traces = []  # summaries over sizes, drawn over the lines of the sizes
                if len(entries) > 1:
                    table = pd.concat([pd.Series(np.asarray(e["values"], float), index=e["steps"]) for e in entries],
                                      axis=1).sort_index()
                    table = table[(table.notna().sum(axis=1) == table.notna().any().sum()) & table.notna().any(axis=1)]
                    if log_x:
                        table = table[table.index > 0]  # step 0 has no place on the log axis
                    if "mean" in summaries:
                        mean, sd = table.mean(axis=1), table.std(axis=1, ddof=1)
                        figure.add_trace(_sd_band(table.index, mean, sd, INK, .13, legendgroup="mean"),
                                         row=row_index, col=col_index)
                        traces.append(go.Scatter(
                            x=table.index, y=mean, mode="lines", name="mean over sizes ± SD",
                            legendgroup="mean", legendrank=900, showlegend=first("mean"), customdata=sd,
                            line=dict(color=INK, width=2.4, dash=dash),
                            hovertemplate=f"{metric} · {task} · mean over sizes<br>step %{{x}}<br>"
                                          "%{y:.3f} ± %{customdata:.3f} SD<extra></extra>"))
                    if "median" in summaries:
                        traces.append(go.Scatter(
                            x=table.index, y=table.median(axis=1), mode="lines", name="median over sizes",
                            legendgroup="median", legendrank=901, showlegend=first("median"),
                            line=dict(color=_rgba(INK, .5), width=2.2, dash=median_dash),
                            hovertemplate=f"{metric} · {task} · median over sizes<br>step %{{x}}<br>%{{y:.3f}}"
                                          "<extra></extra>"))
                for entry in entries:
                    figure.add_trace(go.Scatter(
                        x=entry["steps"], y=entry["values"], mode="lines", name=_size_label(entry["model"]),
                        legendgroup=entry["model"], showlegend=first(entry["model"]),
                        line=dict(color=colors[entry["model"]], width=1.3, dash=dash),
                        hovertemplate=f"{metric} · {task} · {_size_label(entry['model'])}"
                                      "<br>step %{x}<br>%{y:.3f}<extra></extra>"), row=row_index, col=col_index)
                figure.add_traces(traces, rows=row_index, cols=col_index)
    _theme(figure, title)
    if log_x:
        figure.update_xaxes(type="log")
    figure.update_layout(height=max(360, 120 * len(rows)), margin=dict(l=70, r=80, t=96, b=48),
                         legend=dict(orientation="h", y=-.03, yanchor="top", x=0))
    figure.update_annotations(font=dict(family=SANS, size=11))
    return apply_dark(figure) if dark else figure


def _size_stat_grid(trends, dark, log_x, title, stats):
    """RQ2 trend grid: one value per centrality, so its mean and median are the ones over model sizes.
    `stats` puts them in the same plot (median dashed) or in one row each ("separate")."""
    rows = [(f"{metric} · {stat} over sizes", [(metric, "solid")], (stat,))
            for metric in trends["metrics"] for stat in ("mean", "median")] if stats == "separate" else None
    return topology_trend_grid(trends, dark=dark, log_x=log_x, title=title, rows=rows, median_dash="dash")


def churn_trend_grid(trends, dark=False, log_x=True, stats="together"):
    """RQ2 small multiples: hub-set churn (turnover) over training, rows = centrality, cols = task, one
    line per size. Answers how much hub membership churns across centralities, tasks and sizes."""
    return _size_stat_grid(trends, dark, log_x, "RQ2 — hub churn (1 - Jaccard of consecutive hub sets)  "
                           "(row = centrality · column = task · line = size)", stats)


def hub_persistence_grid(trends, dark=False, log_x=True, stats="together"):
    """RQ2 small multiples: consecutive-checkpoint hub-set persistence = 1 - churn, rows = centrality,
    cols = task, one line per size. Answers how stable the upper-tail hub set is between checkpoints."""
    flipped = {"metrics": trends["metrics"], "tasks": trends["tasks"],
               "series": {key: [{**entry, "values": 1.0 - np.asarray(entry["values"], dtype=float)}
                                for entry in entries] for key, entries in trends["series"].items()}}
    return _size_stat_grid(flipped, dark, log_x, "RQ2 — hub-set persistence (Jaccard with previous checkpoint)  "
                           "(row = centrality · column = task · line = size)", stats)


def scree_grid(grid, metric, step, dark=False):
    """RQ2 scree small multiples: sorted centrality values + elbow cut at one checkpoint, cols = task,
    rows = model size. Answers where the hub cut-off sits and how it varies by task and size."""
    tasks, models, cells = grid["tasks"], grid["models"], grid["cells"]
    if not cells:
        figure = empty("RQ2 — scree", "No components at this checkpoint for this selection.")
        return apply_dark(figure) if dark else figure
    line = PALETTE_DARK[0] if dark else PALETTE[0]
    figure = make_subplots(rows=len(models), cols=len(tasks), column_titles=list(tasks),
                           row_titles=[_size_label(model) for model in models],
                           vertical_spacing=min(.04, .9 / max(1, len(models))), horizontal_spacing=.03)
    for row_index, model in enumerate(models, 1):
        for col_index, task in enumerate(tasks, 1):
            cell = cells.get((task, model))
            if not cell:
                continue
            values = cell["values"]
            figure.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=values, mode="lines",
                line=dict(color=line, width=1.3), showlegend=False,
                hovertemplate="rank %{x}<br>value %{y:.3f}<extra></extra>"), row=row_index, col=col_index)
            if cell["elbow"] is not None:
                figure.add_vline(x=cell["elbow"] + 1, line=dict(color=INK, width=1, dash="dot"),
                                 row=row_index, col=col_index)
    _theme(figure, f"RQ2 — scree ({metric}, step {step}); elbow top-k cut marked  (row = size · column = task)")
    figure.update_layout(height=max(360, 140 * len(models)), margin=dict(l=60, r=60, t=96, b=40))
    figure.update_annotations(font=dict(family=SANS, size=11))
    return apply_dark(figure) if dark else figure


def composition_metric_grid(grid, model, dark=False, log_x=True):
    """RQ2 composition small multiples: hub component-type fractions over training, rows = centrality,
    cols = task, at one model size. Answers what makes up the hub set across centralities and tasks."""
    metrics, tasks, cells = grid["metrics"], grid["tasks"], grid["cells"]
    if not cells:
        figure = empty("RQ2 — hub composition", "No hub composition at this size for this selection.")
        return apply_dark(figure) if dark else figure
    types = sorted({t for df in cells.values() for t in df["type"].unique()})
    palette = PALETTE_DARK if dark else PALETTE
    colors = {site: palette[index % len(palette)] for index, site in enumerate(types)}
    figure = make_subplots(rows=len(metrics), cols=len(tasks), shared_xaxes=True, column_titles=list(tasks),
                           row_titles=list(metrics), vertical_spacing=min(.03, .9 / max(1, len(metrics))),
                           horizontal_spacing=.015)
    seen = set()
    for row_index, metric in enumerate(metrics, 1):
        for col_index, task in enumerate(tasks, 1):
            df = cells.get((metric, task))
            if df is None:
                continue
            pivot = df.pivot_table(index="step", columns="type", values="fraction", aggfunc="first").fillna(0.0)
            for site in types:
                if site not in pivot.columns:
                    continue
                show = site not in seen
                seen.add(site)
                figure.add_trace(go.Scatter(x=pivot.index, y=pivot[site], mode="lines", name=site_label(site),
                    legendgroup=site, showlegend=show, stackgroup=f"s{row_index}_{col_index}",
                    line=dict(width=0, color=colors[site]), fillcolor=colors[site],
                    hovertemplate=f"{site_label(site)} · {metric} · {task}<br>step %{{x}}<br>%{{y:.2f}}<extra></extra>"),
                    row=row_index, col=col_index)
    _theme(figure, f"RQ2 — hub composition ({_size_label(model)})  (row = centrality · column = task)")
    if log_x:
        figure.update_xaxes(type="log")
    figure.update_yaxes(range=[0, 1], showticklabels=False)
    figure.update_layout(height=max(360, 130 * len(metrics)), margin=dict(l=70, r=80, t=96, b=48),
                         legend=dict(orientation="h", y=-.03, yanchor="top"))
    figure.update_annotations(font=dict(family=SANS, size=11))
    return apply_dark(figure) if dark else figure


def overlap_metric_grid(overlaps, size_label, dark=False):
    """RQ2 overlap small multiples: task-pair hub-set Jaccard over training, one heatmap row per
    centrality, at the selected model size. Answers whether tasks share hubs, and whether it depends
    on the centrality."""
    metrics, per_metric = overlaps["metrics"], overlaps["per_metric"]
    if not metrics:
        figure = empty("RQ2 — hub overlap", "No overlapping tasks at this size for this selection.")
        return apply_dark(figure) if dark else figure
    figure = make_subplots(rows=len(metrics), cols=1, row_titles=list(metrics),
                           vertical_spacing=min(.06, .9 / max(1, len(metrics))))
    for row_index, metric in enumerate(metrics, 1):
        overlap = per_metric[metric]
        figure.add_trace(go.Heatmap(z=overlap["matrix"], x=overlap["steps"], y=overlap["pairs"], zmin=0, zmax=1,
            coloraxis="coloraxis", hovertemplate="%{y}<br>step %{x}: Jaccard %{z:.2f}<extra></extra>"),
            row=row_index, col=1)
    _theme(figure, f"RQ2 — hub overlap across tasks ({size_label})  (row = centrality · cell = task-pair × step)")
    figure.update_layout(coloraxis=dict(colorscale="YlGnBu", cmin=0, cmax=1,
                                        colorbar=dict(title="Jaccard", thickness=12)),
                         height=max(360, 150 * len(metrics)), margin=dict(l=140, r=20, t=96, b=40))
    figure.update_annotations(font=dict(family=SANS, size=11))
    return apply_dark(figure) if dark else figure


def hub_membership_grid(data, step, dark=False):
    """RQ2 cross-metric hub membership at one checkpoint: rows = component (layer-first), cols =
    centrality, filled where the component is a hub under that centrality. Answers which components
    are hubs under which centrality measures."""
    components, metrics, member = data["components"], data["metrics"], data["member"]
    if not components:
        figure = empty("RQ2 — hub membership", "No hub members at this checkpoint for this selection.")
        return apply_dark(figure) if dark else figure
    z = [[1 if member.get((component, metric)) else 0 for metric in metrics] for component in components]
    labels = [component_label(component) for component in components]
    figure = go.Figure(go.Heatmap(z=z, x=metrics, y=labels, zmin=0, zmax=1, showscale=False, xgap=1, ygap=1,
        colorscale=[[0, _rgba(MUTED, .12)], [1, PALETTE[2]]],
        customdata=[["hub" if value else "—" for value in row] for row in z],
        hovertemplate="%{y} · %{x}: %{customdata}<extra></extra>"))
    _theme(figure, f"RQ2 — hub membership by centrality (step {step})")
    figure.update_xaxes(tickangle=-30)
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(height=max(360, 16 * len(components) + 150), margin=dict(l=130, r=20, t=90, b=80))
    return apply_dark(figure) if dark else figure


MAX_LABELLED_METRICS = 25  # more metrics leave no room for the numbers in the co-movement cells


def metric_comovement_heatmap(data, dark=False):
    """Lower-triangular metric x metric correlation of trajectories: red = the two metrics rise and fall
    together, blue = opposite. The numbers are in the hover, and in the cells when there is room."""
    metrics, matrix = data["metrics"], data["matrix"]
    if not metrics:
        figure = empty("Metric co-movement", "No settings for this selection.")
        return apply_dark(figure) if dark else figure
    spread, blank = data.get("sd"), [[float("nan")] * len(metrics) for _ in metrics]
    sds, counts = spread or blank, data.get("n") or blank
    roomy = len(metrics) <= MAX_LABELLED_METRICS
    text = [["" if (value is None or math.isnan(value)) else f"{value:.2f}" + (f"<br>±{sd:.2f}" if sd == sd else "")
             for value, sd in zip(row, sd_row)] for row, sd_row in zip(matrix, sds)] if roomy else None
    labels = [predictor_alias(metric) for metric in metrics]
    customdata = [[[sd, n] for sd, n in zip(*rows)] for rows in zip(sds, counts)]
    figure = go.Figure(go.Heatmap(
        z=matrix, x=labels, y=labels, customdata=customdata, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
        text=text, texttemplate="%{text}" if roomy else None, textfont=dict(size=9), xgap=1, ygap=1,
        hoverongaps=False,
        hovertemplate="%{y} ↔ %{x}: %{z:.2f}" + (" ± %{customdata[0]:.2f} SD over settings" if spread else "")
                      + ("<br>defined in %{customdata[1]} settings" if data.get("n") else "")
                      + "<extra></extra>", colorbar=dict(title="r", thickness=12)))
    _family_lines(figure, metrics, columns=True)
    _theme(figure, "Metric co-movement (correlation of trajectories"
           + (f", mean{' ± SD' if roomy else ''} over settings)" if spread else ")"))
    figure.update_yaxes(type="category", autorange="reversed", dtick=1, showgrid=False)
    figure.update_xaxes(type="category", showgrid=False, tickangle=-90 if not roomy else -45, dtick=1)
    if not roomy:
        figure.update_xaxes(tickfont_size=10)
        figure.update_yaxes(tickfont_size=10)
    figure.update_layout(height=max(360, (30 if roomy else 15) * len(metrics) + 370),
                         margin=dict(l=300, r=20, t=90, b=280))
    return apply_dark(figure) if dark else figure


def _stars_by_row(z, bands):
    """Per-row significance stars: each row's own ±1.96/√n_eff band (bands differ by setting)."""
    return [[STAR if (v is not None and not math.isnan(v) and band == band and abs(v) > band) else ""
             for v in row] for row, band in zip(z, bands)]


def rq1_crosscorr_task(task, entries, lags, dark=False, title=None):
    """Lead-lag cross-correlation heatmap for one task: rows are model×metric (grouped by model),
    columns are lags. Positive lag = metric leads performance; a star beats the noise band. Reused
    by RQ2 (hub turnover ↔ score) via the `title` override."""
    title = title or f"RQ1 — lead-lag cross-correlation · {task}"
    figure = go.Figure()
    if not entries or not lags:
        _theme(figure, title)
        return apply_dark(figure) if dark else figure
    y = [f"{_size_label(entry['model'])} · {entry['metric']}" for entry in entries]
    z = [entry["values"] for entry in entries]
    figure.add_trace(go.Heatmap(z=z, x=[str(l) for l in lags], y=y, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, colorbar=dict(title="corr"),
        text=_stars_by_row(z, [entry["band"] for entry in entries]), texttemplate="%{text}",
        hovertemplate="%{y}<br>lag %{x}: %{z:.2f}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="lag (checkpoints; &gt;0 = metric leads performance)")
    figure.update_yaxes(autorange="reversed")
    for index in range(1, len(entries)):
        if entries[index]["model"] != entries[index - 1]["model"]:
            figure.add_hline(y=index - .5, line_color=MUTED, line_width=1, opacity=.4)
    _theme(figure, title)
    figure.update_layout(height=max(320, 20 * len(entries) + 150), margin=dict(l=200, r=20, t=50, b=50))
    return apply_dark(figure) if dark else figure


LAG_AXIS = "lag (checkpoints)  ·  &lt;0 score changes first  ·  &gt;0 metric changes first"


def _lag_panels(titles, lags, height, title):
    """2 x 3 grid of lag panels sharing both axes, with lag 0 marked in each."""
    figure = make_subplots(rows=2, cols=3, shared_xaxes=True, shared_yaxes=True, subplot_titles=titles,
                           horizontal_spacing=.02, vertical_spacing=.09)
    for index in range(len(titles)):
        figure.add_vline(x=0, line=dict(color=MUTED, width=1, dash="dot"), row=index // 3 + 1, col=index % 3 + 1)
    figure.update_xaxes(range=[lags[0] - .5, lags[-1] + .5], dtick=2 if len(lags) <= 21 else 5, showticklabels=True)
    figure.update_xaxes(title_text=LAG_AXIS, row=2, col=2)
    figure.update_yaxes(autorange="reversed", type="category")
    _theme(figure, title)
    figure.update_layout(height=height, margin=dict(l=160, r=20, t=80, b=60))
    for annotation in figure.layout.annotations:
        annotation.font = dict(family=SANS, size=12, color=MUTED)
    return figure


def rq1_lag_overview(overview, dark=False):
    """Mean lead-lag correlation with the score, metric x lag, one panel per task plus all tasks.

    A star marks cells where at least half the settings exceed their own noise band."""
    title = "RQ1 — lead-lag with the score, mean over model sizes"
    lags, metrics = overview["lags"], overview["metrics"]
    if not lags or not metrics:
        figure = empty(title)
        return apply_dark(figure) if dark else figure
    panels = overview["panels"]
    means = [abs(c["mean"]) for _, panel in panels for row in panel.values() for c in row if c["n"]]
    # Averages over sizes are small, so the scale follows the data instead of running to ±1.
    limit = max(.1, math.ceil(max(means) * 10) / 10)
    figure = _lag_panels([name for name, _ in panels], lags, 2 * 22 * len(metrics) + 220, title)
    for index, (name, panel) in enumerate(panels):
        cells = [panel[metric] for metric in metrics]
        figure.add_trace(go.Heatmap(
            z=[[c["mean"] for c in row] for row in cells], x=lags, y=metrics, coloraxis="coloraxis",
            text=[[STAR if c["n"] and c["share"] >= .5 else "" for c in row] for row in cells], texttemplate="%{text}",
            customdata=[[[c["low"], c["high"], c["share"] * 100, c["n"]] for c in row] for row in cells],
            hovertemplate=f"{name} · %{{y}}<br>lag %{{x}}: mean r %{{z:.2f}}<br>range %{{customdata[0]:.2f}} to "
                          "%{customdata[1]:.2f}<br>%{customdata[2]:.0f}% of %{customdata[3]} settings beyond "
                          "their noise band<extra></extra>"), row=index // 3 + 1, col=index % 3 + 1)
    figure.update_layout(coloraxis=dict(colorscale="RdBu", reversescale=True, cmin=-limit, cmax=limit,
                                        colorbar=dict(title="mean r")))
    return apply_dark(figure) if dark else figure


def rq1_lag_metric(crosscorr, metric, dark=False):
    """Lead-lag correlation of one metric with the score, model size x lag, one panel per task."""
    title = f"RQ1 — lead-lag with the score by model size · {metric}"
    lags, tasks = crosscorr["lags"], crosscorr["tasks"]
    rows = {task: [e for e in crosscorr["per_task"][task] if e["metric"] == metric] for task in tasks}
    if not lags or not any(np.isfinite(e["values"]).any() for entries in rows.values() for e in entries):
        figure = empty(title, "This metric never varies at this threshold / ablation")
        return apply_dark(figure) if dark else figure
    models = sorted({e["model"] for entries in rows.values() for e in entries}, key=model_size_key)
    figure = _lag_panels(tasks, lags, 2 * 22 * len(models) + 220, title)
    figure.update_yaxes(categoryorder="array", categoryarray=[_size_label(m) for m in models])
    for index, task in enumerate(tasks):
        z = [e["values"] for e in rows[task]]
        figure.add_trace(go.Heatmap(
            z=z, x=lags, y=[_size_label(e["model"]) for e in rows[task]], coloraxis="coloraxis",
            text=_stars_by_row(z, [e["band"] for e in rows[task]]), texttemplate="%{text}",
            hovertemplate=f"{task} · %{{y}}<br>lag %{{x}}: r %{{z:.2f}}<extra></extra>"),
            row=index // 3 + 1, col=index % 3 + 1)
    figure.update_layout(coloraxis=dict(colorscale="RdBu", reversescale=True, cmin=-1, cmax=1,
                                        colorbar=dict(title="r")))
    return apply_dark(figure) if dark else figure


def _leadlag_lobes(means, significant, lags, sds=None):
    """Every significant lobe of a cross-correlation row, not just the single largest peak.

    Returns one entry per contiguous run of significant lags — its peak the maximum |value| in the
    run, `lo_lag`/`hi_lag` the run's extent — so a metric significant at both a lag and a lead shows
    both. When nothing is significant, a single non-significant entry at the global |value| peak
    (drawn hollow). Empty when the row is undefined everywhere. `means` / `significant` are per-lag
    lists aligned to `lags`; `sds` adds the SD at each peak as `peak_sd`."""
    sds = [float("nan")] * len(lags) if sds is None else sds
    defined = [i for i, m in enumerate(means)
               if m is not None and not (isinstance(m, float) and math.isnan(m))]
    if not defined:
        return []
    runs, run = [], []
    for i in defined:  # group consecutive significant lags (a gap or an n.s. lag ends a run)
        if significant[i]:
            if run and i != run[-1] + 1:
                runs.append(run)
                run = []
            run.append(i)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    if not runs:  # nothing significant: the best-guess peak, shown hollow
        peak = max(defined, key=lambda i: abs(means[i]))
        return [{"peak_lag": lags[peak], "peak_value": means[peak], "peak_sd": sds[peak], "lo_lag": lags[peak],
                 "hi_lag": lags[peak], "significant": False}]
    lobes = []
    for run in runs:
        peak = max(run, key=lambda i: abs(means[i]))
        lobes.append({"peak_lag": lags[peak], "peak_value": means[peak], "peak_sd": sds[peak], "lo_lag": lags[run[0]],
                      "hi_lag": lags[run[-1]], "significant": True})
    return lobes


def _leadlag_facets_from_overview(overview):
    """Adapt rq.lag_overview output to rq_leadlag_dots facets: one facet per task panel, one row
    per metric carrying every significant lobe of its mean-over-sizes lead-lag profile."""
    lags = overview["lags"]
    facets = []
    for title, panel in overview["panels"]:
        rows = []
        for metric in overview["metrics"]:
            cells = panel[metric]
            means = [c["mean"] if c["n"] else float("nan") for c in cells]
            # Significant where the mean-over-sizes effect beats its pooled noise band, rather than
            # requiring a majority of the individually noisier sizes to each clear their own band.
            significant = [bool(c["n"]) and c["band"] == c["band"] and abs(c["mean"]) > c["band"]
                           for c in cells]
            lobes = _leadlag_lobes(means, significant, lags, [c["sd"] for c in cells])
            if lobes:
                rows.append({"label": metric, "lobes": lobes})
        if rows:
            facets.append({"title": title, "rows": rows})
    return facets, lags


def rq_leadlag_dots(facets, lags, title, dark=False, order=None):
    """Lead-lag "timing" dot plot shared by RQ1 / RQ2 / Topology+Hub.

    One row per series; a dot sits at its peak lag on a lag axis centred at 0 — left of centre the
    score changes first (the metric reacts), right of centre the metric changes first (it leads).
    Colour is the sign of the peak correlation (blue positive, red negative); a bar spans the
    contiguous run of significant lags; the dot is filled when the peak is beyond the ±noise band
    and hollow otherwise. A metric with two separated significant lobes (e.g. a lag and a lead) gets
    a dot for each, so its full timing shows rather than collapsing to one peak. `facets` is a list
    of {title, rows}; each row is {label, lobes:[{peak_lag, peak_value, lo_lag, hi_lag, significant}]}.
    Metrics share one y order across facets: `order` (labels, top first), else first appearance. One facet renders a single panel, several a grid."""
    palette = PALETTE_DARK if dark else PALETTE
    muted = MUTED_DARK if dark else MUTED
    if not facets or not lags:
        figure = empty(title)
        return apply_dark(figure) if dark else figure
    labels = []
    for facet in facets:
        for row in facet["rows"]:
            if row["label"] not in labels:
                labels.append(row["label"])
    if order is not None:
        rank = {label: position for position, label in enumerate(order)}
        labels.sort(key=lambda label: rank.get(label, len(rank)))  # stable: unranked ones stay last, as found
    cols = min(3, len(facets))
    rows_n = math.ceil(len(facets) / cols)
    titles = [facet["title"] for facet in facets] + [""] * (rows_n * cols - len(facets))
    figure = make_subplots(rows=rows_n, cols=cols, shared_xaxes=True, shared_yaxes=True,
                           subplot_titles=titles, horizontal_spacing=.05,
                           vertical_spacing=.14 if rows_n > 1 else .1)
    for index, facet in enumerate(facets):
        r, c = index // cols + 1, index % cols + 1
        for row in facet["rows"]:
            for lobe in row["lobes"]:
                color = palette[0] if lobe["peak_value"] >= 0 else palette[3]
                if lobe["significant"] and lobe["lo_lag"] != lobe["hi_lag"]:
                    figure.add_trace(go.Scatter(
                        x=[lobe["lo_lag"], lobe["hi_lag"]], y=[row["label"], row["label"]], mode="lines",
                        line=dict(color=color, width=5), opacity=.3, hoverinfo="skip", showlegend=False),
                        row=r, col=c)
                lead = (f"leads +{lobe['peak_lag']}" if lobe["peak_lag"] > 0 else
                        f"lags {lobe['peak_lag']}" if lobe["peak_lag"] < 0 else "coincident (lag 0)")
                figure.add_trace(go.Scatter(
                    x=[lobe["peak_lag"]], y=[row["label"]], mode="markers",
                    # Dot area grows with |r| so strong effects read as large, weak ones as small.
                    marker=dict(size=6 + 16 * min(1.0, abs(lobe["peak_value"])),
                                color=color if lobe["significant"] else "rgba(0,0,0,0)",
                                line=dict(color=color, width=2)),
                    customdata=[[lobe["peak_value"], lead, "✶" if lobe["significant"] else "n.s.",
                                 f" ± {sd:.2f} SD" if (sd := lobe.get("peak_sd", float("nan"))) == sd else ""]],
                    hovertemplate=f"{facet['title']} · {row['label']}<br>peak r "
                                  "%{customdata[0]:+.2f}%{customdata[3]} (%{customdata[2]}) · %{customdata[1]}<extra></extra>",
                    showlegend=False), row=r, col=c)
    figure.update_xaxes(range=[lags[0] - .5, lags[-1] + .5], dtick=2 if len(lags) <= 21 else 5,
                        zeroline=False)
    figure.update_xaxes(title_text=LAG_AXIS, row=rows_n, col=2 if cols >= 2 else 1)
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)), type="category",
                        range=[-.8, len(labels) - .2])  # pad so top/bottom dots clear the panel frame
    _theme(figure, title)
    # Prominent zero line, over the grid and behind the dots: lag 0 is the reference for leads and lags.
    figure.update_xaxes(zeroline=True, zerolinewidth=4, zerolinecolor=INK)
    figure.update_layout(height=max(320, 24 * len(labels) * rows_n + 150),
                         margin=dict(l=170 if order is None else 290, r=30, t=70, b=70))
    for annotation in figure.layout.annotations:
        if annotation.text in titles and annotation.text:
            annotation.font = dict(family=SANS, size=12, color=muted)
    return apply_dark(figure) if dark else figure


def leadlag_dots(overview, title, dark=False, order=None):
    """Timing dot plot from an rq.lag_overview dict (shared by RQ1 / RQ2 / Topology+Hub): one panel
    per task plus all-tasks, one dot per significant lobe of each series' mean-over-sizes profile.

    `order` (predictor names, top first) sets the rows and shows predictor_alias names, to read the plot
    next to coefficient_distributions."""
    facets, lags = _leadlag_facets_from_overview(overview)
    if order is not None:
        for facet in facets:
            for row in facet["rows"]:
                row["label"] = predictor_alias(row["label"])
        return rq_leadlag_dots(facets, lags, title, dark=dark, order=[predictor_alias(name) for name in order])
    return rq_leadlag_dots(facets, lags, title, dark=dark)


def rq1_lag_dots(overview, dark=False):
    """RQ1 lead-lag timing dot plot (headline): peak lag per topology metric, one panel per task."""
    return leadlag_dots(overview, "RQ1 — lead-lag timing with the score (peak lag per metric)", dark=dark)


def rq2_churn_summary(summary, dark=False):
    """RQ2 headline heatmap: how much the hub set is reassigned over training, per (task, size).

    Colour is the late-training churn (mean over the last third of checkpoints) — low = roles have
    settled, high = prominence is still being reassigned. The in-cell text reads early→late so the
    settling is visible directly, with the SDs over checkpoints below, and hover adds the median and checkpoint count."""
    title = "RQ2 — hub reassignment: churn early → late (low late = roles settle)"
    cells, tasks, models = summary["cells"], summary["tasks"], summary["models"]
    if not cells:
        figure = empty(title, "No hub churn for this threshold / ablation / quantile")
        return apply_dark(figure) if dark else figure
    late = [[cells.get((t, m), {}).get("late", float("nan")) for m in models] for t in tasks]
    # Churn is in [0, 1]; most settles low, so stretch the scale to the data for contrast.
    finite = [v for row in late for v in row if v == v]
    vmax = max(.2, math.ceil(max(finite) * 10) / 10) if finite else 1.0
    def cell_text(cell):
        if cell is None:
            return ""
        means = f"{cell['early']:.2f}→{cell['late']:.2f}"
        if math.isnan(cell["late_sd"]):  # one checkpoint per third: no SD
            return means
        return f"{means}<br>±{cell['early_sd']:.2f} ±{cell['late_sd']:.2f}"
    text = [[cell_text(cells.get((t, m))) for m in models] for t in tasks]
    customdata = [[[cells.get((t, m), {}).get("early", float("nan")),
                    cells.get((t, m), {}).get("median", float("nan")),
                    cells.get((t, m), {}).get("n", 0), cells.get((t, m), {}).get("early_sd", float("nan")),
                    cells.get((t, m), {}).get("late_sd", float("nan"))] for m in models] for t in tasks]
    figure = go.Figure(go.Heatmap(
        z=late, x=[_size_label(m) for m in models], y=tasks, zmin=0, zmax=vmax,
        colorscale="Blues", colorbar=dict(title="late churn"), text=text, texttemplate="%{text}",
        customdata=customdata,
        hovertemplate="%{y} · %{x}<br>late churn %{z:.2f} ± %{customdata[4]:.2f} SD "
                      "(early %{customdata[0]:.2f} ± %{customdata[3]:.2f})"
                      "<br>median %{customdata[1]:.2f} · %{customdata[2]} checkpoints<extra></extra>"))
    figure.update_xaxes(type="category", title_text="model size")
    figure.update_yaxes(type="category", autorange="reversed")
    _theme(figure, title)
    figure.update_layout(height=max(260, 44 * len(tasks) + 170), margin=dict(l=130, r=20, t=60, b=46))
    return apply_dark(figure) if dark else figure


def rq2_turnover(rows, log_x=True):
    """Hub turnover (churn) against oriented behavioral score on a shared training axis."""
    rows = rows.sort_values("step")
    x, zero_at = axis_positions(rows.step, log_x)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    if rows.churn.notna().any():
        figure.add_trace(go.Scatter(x=x, y=rows.churn, mode="lines", name="hub turnover (churn)",
                                    legendgroup="hub turnover (churn)", line=dict(color=LINE_PALETTE[3], width=2), customdata=rows.step,
                                    hovertemplate="step %{customdata}<br>churn %{y:.2f}<extra></extra>"), secondary_y=False)
    if "oriented_clean_score" in rows and rows.oriented_clean_score.notna().any():
        figure.add_trace(go.Scatter(x=x, y=rows.oriented_clean_score, mode="lines", name="behavioral score (↑ better)",
                                    legendgroup="behavioral score (↑ better)", line=dict(color=LINE_PALETTE[0], width=2), customdata=rows.step,
                                    hovertemplate="step %{customdata}<br>score %{y:.3f}<extra></extra>"), secondary_y=True)
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text="turnover (1 − Jaccard to previous)", secondary_y=False)
    figure.update_yaxes(title_text="behavioral score", secondary_y=True)
    _theme(figure, "RQ2 — hub turnover vs behavioral score")
    figure.update_layout(height=420, legend=dict(orientation="h", y=-.2))
    return figure


def rq2_scree(values, quantile, fixed_k, elbow_k, step):
    """Sorted centrality scree at one checkpoint with quantile, fixed-k and auto-elbow cuts marked."""
    y = sorted((v for v in values if v == v), reverse=True)
    figure = go.Figure(go.Scatter(x=list(range(1, len(y) + 1)), y=y, mode="lines+markers",
                                  line=dict(color=PALETTE[0]), marker=dict(size=4), name="centrality"))
    elbow_active = quantile is not None and quantile < 0  # ELBOW_QUANTILE sentinel
    quantile_k = int(round((1 - quantile) * len(y))) if not elbow_active else None
    elbow_cut = (elbow_k + 1) if elbow_k is not None else None
    cuts = (("quantile cut" + ("" if elbow_active else f" q{quantile:g}") +
             (" (comparison only)" if elbow_active else " → ACTIVE hub set"), quantile_k, PALETTE[1]),
            ("fixed k (comparison only)", fixed_k, PALETTE[2]),
            (f"auto-elbow k={elbow_k}" + (" → ACTIVE hub set" if elbow_active else " (comparison only)"),
             elbow_cut, PALETTE[3]))
    for label, k, color in cuts:
        if k:
            figure.add_vline(x=k, line_dash="dash", line_color=color, annotation_text=label,
                             annotation_position="top", annotation_font_size=10)
    figure.update_xaxes(title_text="component rank (1 = highest centrality)")
    figure.update_yaxes(title_text="centrality value")
    definition = "the elbow top-k defines the hub set" if elbow_active else "the quantile cut defines the hub set"
    _theme(figure, f"RQ2 — centrality scree at step {step} ({definition})")
    figure.update_layout(height=380)
    return figure


def rq2_composition(rows, log_x=True):
    """Stacked hub component-type fractions over training."""
    rows = rows.sort_values("step")
    pivot = rows.pivot_table(index="step", columns="type", values="fraction", aggfunc="first").fillna(0).sort_index()
    x, zero_at = axis_positions(pivot.index, log_x)
    figure = go.Figure()
    for offset, kind in enumerate(pivot.columns):
        figure.add_trace(go.Scatter(x=x, y=pivot[kind], mode="lines", name=str(kind), stackgroup="one",
                                    line=dict(width=.6, color=PALETTE[offset % len(PALETTE)]),
                                    hovertemplate=f"{kind}: %{{y:.2f}}<extra></extra>"))
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text="fraction of hub members", range=[0, 1])
    _theme(figure, "RQ2 — hub component-type composition over training")
    figure.update_layout(height=420, legend=dict(orientation="h", y=-.2))
    return figure


def rq2_overlap(series_by_pair, log_x=True):
    """Hub-set Jaccard overlap between task pairs over training (one line per pair)."""
    figure = go.Figure()
    zero_at = None
    for pair, rows in series_by_pair.items():
        rows = rows.sort_values("step")
        x, zero_here = axis_positions(rows.step, log_x)
        zero_at = zero_at or zero_here
        figure.add_trace(go.Scatter(x=x, y=rows.jaccard, mode="lines", name=pair, customdata=rows.step,
                                    hovertemplate="step %{customdata}<br>Jaccard %{y:.2f}<extra>%{fullData.name}</extra>"))
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text="hub-set Jaccard overlap", range=[0, 1])
    if not series_by_pair:
        figure.add_annotation(text="No sibling-task exports found for this model size", showarrow=False,
                              x=.5, y=.5, xref="paper", yref="paper")
    _theme(figure, "RQ2 — hub overlap across tasks (same model size)")
    figure.update_layout(height=400, legend=dict(orientation="h", y=-.2))
    return figure


def rq2_turnover_table(grid, dark=False, quantity="churn", series_label="centrality metric"):
    """RQ2: a headline lag-0 ↔ score result as a heatmap-coloured, scrollable table — one row per
    task, columns grouped (by centrality metric, or by hub component type) then model size, cell =
    lag-0 cross-correlation. `quantity` names the correlated series in the caption (churn / composition).

    Built like the RQ1 regression table: a robust (percentile) colour scale, a bold star for cells
    beyond their own ±1.96/√n_eff band, a header count of how many settings each column group is
    significant in, and distinct empty cells — "×" = the series is constant in that setting (its
    correlation is undefined, not 0), "—" = constant behavioral score, shaded = no data."""
    cells, metrics = grid["cells"], grid["metrics"]
    models, tasks = grid["models"], grid["tasks"]
    if not cells or not models or not metrics:
        return html.Div("No settings with hub data for this threshold / ablation / quantile.", className="note")
    border = GRID_DARK if dark else GRID
    muted = MUTED_DARK if dark else MUTED

    def defined(cell):
        return (cell.get("status", "ok") == "ok" and cell["lag0"] is not None
                and not math.isnan(cell["lag0"]))

    def significant(cell):
        return defined(cell) and cell["band"] == cell["band"] and abs(cell["lag0"]) > cell["band"]

    values = [abs(c["lag0"]) for c in cells.values() if defined(c)]
    # Robust colour scale (as in RQ1): one extreme cell shouldn't wash every other cell to white.
    vmax = max(float(np.percentile(values, 98)) if values else .3, .3)
    base_td = {"padding": "3px 7px", "fontSize": "11px", "textAlign": "center",
               "whiteSpace": "nowrap", "border": f"1px solid {border}"}
    head_group = {**base_td, "fontFamily": SANS, "fontWeight": "600", "color": muted, "borderBottom": f"2px solid {border}"}
    head_sub = {**base_td, "fontFamily": SANS, "color": muted}
    corner = {**base_td, "textAlign": "left", "fontWeight": "600", "color": muted}

    # Denominator: (task, size) settings whose behavioral score varies — with a constant score no
    # correlation can be significant, so those settings are excluded (as RQ1 excludes them).
    by_setting = {}
    for (task, model, _), cell in cells.items():
        by_setting.setdefault((task, model), []).append(cell.get("status", "ok"))
    flat = {key for key, statuses in by_setting.items() if all(s == "constant score" for s in statuses)}
    total = len(by_setting) - len(flat)
    head1 = [html.Th("Task", rowSpan=2, style=corner)]
    for metric in metrics:
        group = [cell for (_, _, name), cell in cells.items() if name == metric]
        signs = [cell["lag0"] > 0 for cell in group if significant(cell)]
        n_sig, n_pos, n_def = len(signs), sum(signs), sum(map(defined, group))
        excluded = f"; {len(flat)} with a constant score excluded" if flat else ""
        label = f"hub turnover · {metric}" if quantity == "churn" else metric
        head1.append(html.Th([label, _sig_count(n_sig, total, n_pos, n_sig - n_pos, dark)],
                             colSpan=len(models), style=head_group,
                             title=f"{label}: beyond its noise band in {n_sig} of {total} settings "
                                   f"({n_pos} positive, {n_sig - n_pos} negative; correlation defined "
                                   f"in {n_def}{excluded})"))
    # Last column group, as in RQ1: adjusted R² of the joint regression written out below the table.
    fits = (grid.get("regression") or {}).get("cells", {})
    if fits:
        head1.append(html.Th("adjusted R²", colSpan=len(models), style=head_group,
                             title="adjusted R² of the joint regression of Δ score on every series "
                                   "(the equations below the table)"))
    head2 = [html.Th(_size_label(m), style=head_sub) for _ in range(len(metrics) + bool(fits)) for m in models]

    missing_bg = _rgba(muted, .14)  # distinct tint for "no data at all for this (task, size)"
    body = []
    for task in tasks:
        row = [html.Td(task, style={**base_td, "textAlign": "left", "fontWeight": "600"})]
        for metric in metrics:
            for model in models:
                cell = cells.get((task, model, metric))
                if cell is None:
                    if (task, model) in by_setting:
                        row.append(html.Td("", title=f"no {metric} series in this setting "
                                                     "(absent, or fewer than 5 aligned checkpoints)",
                                           style={**base_td, "color": muted}))
                    else:
                        row.append(html.Td("", title="no data for this setting",
                                           style={**base_td, "backgroundColor": missing_bg}))
                    continue
                status = cell.get("status", "ok")
                if status == "constant score":
                    row.append(html.Td("—", title="constant behavioral score — correlation undefined",
                                       style={**base_td, "color": muted}))
                    continue
                if not defined(cell):
                    row.append(html.Td("×", title=f"{quantity} is constant (no variation) in this setting "
                                                  "— correlation undefined, not 0",
                                       style={**base_td, "color": muted}))
                    continue
                value, band = cell["lag0"], cell["band"]
                background, text_color = _heat_rgba(value, vmax, dark, "div")
                style = {**base_td, "backgroundColor": background, "color": text_color}
                star = significant(cell)
                if star:
                    style["fontWeight"] = "700"
                tip = f"r = {value:+.2f} (band ±{band:.2f})"
                if cell.get("peak_lag") is not None:
                    tip += f" · strongest at lag {cell['peak_lag']:+d}: {cell['peak_value']:+.2f}"
                row.append(html.Td(f"{value:.2f}{STAR if star else ''}", title=tip, style=style))
        for model in models if fits else []:
            fit = fits.get((task, model))
            if fit is None:
                no_setting = (task, model) not in by_setting
                row.append(html.Td("", title="no data for this setting" if no_setting
                                   else "no joint fit (too few checkpoints where every series is defined)",
                                   style={**base_td, **({"backgroundColor": missing_bg} if no_setting
                                                        else {"color": muted})}))
                continue
            value = fit.get("adj_r2")
            if value is None or math.isnan(value):
                statuses = list(fit.get("status", {}).values())
                every_constant = bool(statuses) and all(status == "constant" for status in statuses)
                row.append(html.Td("×" if every_constant else "—",
                                   title=f"every {series_label} series is constant — nothing to fit with"
                                         if every_constant else "constant behavioral score — adj R² undefined",
                                   style={**base_td, "color": muted}))
                continue
            background, text_color = _heat_rgba(value, 1.0, dark, "seq")
            row.append(html.Td(f"{value:.2f}", title=f"adj R² {value:.3f} · n = {fit.get('n')} · "
                                                    f"{fit.get('rank')} predictors kept",
                               style={**base_td, "backgroundColor": background, "color": text_color}))
        body.append(html.Tr(row))
    table = html.Table([html.Thead([html.Tr(head1), html.Tr(head2)]), html.Tbody(body)],
                       style={"borderCollapse": "collapse", "fontFamily": SANS})
    caption = html.Div([
        f"{len(by_setting)} settings · lag-0 {quantity} ↔ behavioral-score correlation (first-differenced) · "
        "see the per-task heatmaps below for the full lead-lag profile. ",
        html.Span(f"{STAR} = beyond the ±1.96/√n_eff band", title="significant"), " · ",
        html.Span("(x/tot · +p −n) in a header = significant in x of tot settings, p positive and n negative",
                  title="tot = (task, size) settings; constant-score settings are excluded"), " · ",
        html.Span("× = constant", title=f"the {series_label} series never varies in this setting"), " · ",
        html.Span("— = constant behavioral score", title="nothing to correlate"), " · ",
        html.Span("shaded = no data", title="no hub data for this setting"),
        *([" · ", html.Span("adjusted R² = joint fit of Δ score on all series",
                            title="the equations below the table; × there = every series constant")]
          if fits else []),
    ], className="note")
    return html.Div([caption, html.Div(table, style={"overflowX": "auto", "maxWidth": "100%"})])


def rq2_equations(grid, kind="turnover", dark=False):
    """RQ2 joint regressions written out as one equation per (task, model size).

    kind='turnover': Δscore on the churn of every centrality metric's hub set; kind='composition':
    Δscore on every hub component-type share. Same rendering as rq1_equations (coloured terms,
    greyed |t| ≤ 2, left-out predictors in the tooltip). Composition shares sum to 1, so in each
    setting one share is aliased with the rest and its effect is absorbed by the others."""
    if kind == "composition":
        label, legend = (lambda p: f"{p} share"), "Component-type colours: "
        note = ("Each type's share of the hub set is first-differenced and z-scored, like Δ score, so "
                "coefficients are standardized (intercept ≈ 0, omitted). Shares sum to 1, so one share "
                "per setting is aliased with the others and left out: read every coefficient as a shift "
                "toward that type relative to the left-out one. Hover a term for its t-statistic, an "
                "equation for the predictors left out of that fit.")
    else:
        label, legend = (lambda p: f"{p} churn"), "Centrality colours: "
        note = ("Each centrality's hub churn (1 − Jaccard to the previous checkpoint) is first-differenced "
                "and z-scored, like Δ score, so coefficients are standardized and comparable (intercept ≈ "
                "0, omitted). Constant churn series are left out. Hover a term for its t-statistic, an "
                "equation for the predictors left out of that fit.")
    empty = {"cells": {}, "models": [], "tasks": [], "predictors": []}
    return regression_equations(grid.get("regression") or empty, "Δ score", note, dark=dark,
                                term_label=label, legend_label=legend,
                                empty_message="No settings with hub data for this threshold / ablation / quantile.")


def rq2_composition_grid(items, order="task", dark=False, log_x=True):
    """RQ2: a single stacked figure of hub component-type composition, one thin row per (task, size).

    Labels are row titles on the side (not between the plots), and every row shares one training axis
    spanning the full step range, so the stacks line up and each occupies little vertical space.
    `order` fixes which label varies slowly down the stack (set upstream in grid_composition)."""
    title = f"RQ2 — hub composition grid (ordered by {'task' if order == 'task' else 'model size'})"
    if not items:
        figure = _theme(go.Figure(), title)
        return apply_dark(figure) if dark else figure
    palette = PALETTE_DARK if dark else PALETTE
    types = sorted({t for item in items for t in item["df"]["type"].unique()})
    colors = {kind: palette[i % len(palette)] for i, kind in enumerate(types)}
    row_titles = [f"{item['task']} · {_size_label(item['model'])}" for item in items]
    # One shared step axis across every row so stacks align and span the whole training range.
    all_steps = sorted({int(s) for item in items for s in item["df"].step.unique()})
    x_full, zero_at = axis_positions(all_steps, log_x)
    position = dict(zip(all_steps, x_full))
    figure = make_subplots(rows=len(items), cols=1, shared_xaxes=True, vertical_spacing=0,
                           row_titles=row_titles)
    shown = set()
    for index, item in enumerate(items, 1):
        pivot = item["df"].pivot_table(index="step", columns="type", values="fraction",
                                       aggfunc="first").fillna(0).sort_index()
        x = [position[int(s)] for s in pivot.index]
        for kind in types:
            if kind not in pivot:
                continue
            figure.add_trace(go.Scatter(x=x, y=pivot[kind], mode="lines", name=str(kind),
                                        stackgroup=f"s{index}", legendgroup=str(kind),
                                        showlegend=kind not in shown,
                                        line=dict(width=.4, color=colors[kind]),
                                        hovertemplate=f"{kind}: %{{y:.2f}}<extra></extra>"), row=index, col=1)
            shown.add(kind)
        figure.update_yaxes(range=[0, 1], showticklabels=False, row=index, col=1)
        figure.update_xaxes(type="log" if log_x else "linear", range=[min(x_full), max(x_full)]
                            if not log_x else [math.log10(min(x_full)), math.log10(max(x_full))], row=index, col=1)
    figure.update_xaxes(title_text="training step" + (" (log scale)" if log_x else ""), row=len(items), col=1)
    # Right-side row titles: smaller and horizontal so the task·size labels stay readable.
    figure.for_each_annotation(lambda a: a.update(font=dict(size=9), textangle=0) if a.text in row_titles else None)
    _theme(figure, title)
    figure.update_layout(height=max(360, 60 * len(items) + 120), legend=dict(orientation="h", y=-.03),
                         margin=dict(l=40, r=120, t=52, b=44))
    return apply_dark(figure) if dark else figure


def rq2_overlap_heatmap(overlap, dark=False):
    """RQ2: all task-pair hub-set Jaccard over training as a pairs×step heatmap (one model size)."""
    title = f"RQ2 — hub overlap across all task pairs · {overlap.get('model', '')}"
    pairs, steps, matrix = overlap["pairs"], overlap["steps"], overlap["matrix"]
    if not pairs or not steps:
        figure = _theme(go.Figure(), title)
        figure.add_annotation(text="No sibling-task hub sets for this model size", showarrow=False,
                              x=.5, y=.5, xref="paper", yref="paper")
        return apply_dark(figure) if dark else figure
    z = [[math.nan if v is None else v for v in row] for row in matrix]
    figure = go.Figure(go.Heatmap(z=z, x=[str(s) for s in steps], y=pairs, zmin=0, zmax=1,
        colorscale="Blues", colorbar=dict(title="Jaccard"),
        hovertemplate="%{y}<br>step %{x}: %{z:.2f}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="training step (recorded checkpoints)")
    figure.update_yaxes(autorange="reversed")
    _theme(figure, title)
    figure.update_layout(height=max(280, 30 * len(pairs) + 160), margin=dict(l=170, r=20, t=50, b=60))
    return apply_dark(figure) if dark else figure


def rq2_members_table(overlap, metric, quantile, dark=False):
    """RQ2: each task's hub nodes at the selected checkpoint, with nodes shared by ≥2 tasks starred."""
    members, shared, step = overlap["members"], overlap["shared"], overlap["step"]
    if not members:
        return html.Div("Select a checkpoint to list the hub nodes per task.", className="note")
    border = GRID_DARK if dark else GRID
    muted = MUTED_DARK if dark else MUTED
    accent = PALETTE_DARK[1] if dark else PALETTE[1]
    base_td = {"padding": "4px 8px", "fontSize": "11.5px", "border": f"1px solid {border}",
               "verticalAlign": "top", "textAlign": "left"}
    rows = []
    for task in overlap["tasks"]:
        nodes = members.get(task, [])
        chips = []
        for node in nodes:
            is_shared = shared.get(node, 0) >= 2
            chips.append(html.Span((node + (STAR if is_shared else "")) + "  ",
                                   style={"color": accent if is_shared else (INK_DARK if dark else INK),
                                          "fontWeight": "600" if is_shared else "400"}))
        rows.append(html.Tr([html.Td(task, style={**base_td, "fontWeight": "600", "whiteSpace": "nowrap"}),
                             html.Td(chips or "—", style=base_td)]))
    header = html.Tr([html.Th("Task", style={**base_td, "color": muted}),
                      html.Th(f"Hub nodes at step {step} ({STAR} = shared by ≥2 tasks)", style={**base_td, "color": muted})])
    table = html.Table([html.Thead(header), html.Tbody(rows)],
                       style={"borderCollapse": "collapse", "fontFamily": SANS, "width": "100%"})
    caption = html.Div(f"Upper-tail hub sets · metric {metric} · quantile q{quantile:g}", className="note")
    return html.Div([caption, html.Div(table, style={"overflowX": "auto", "maxWidth": "100%"})])


def _segments(breaks):
    """ruptures breakpoints (segment ends, last = n) -> list of (start, end) index spans."""
    spans, start = [], 0
    for end in breaks:
        spans.append((start, end))
        start = end
    return spans


def rq3_changepoints(steps, values, breaks, label, log_x=True):
    """Overview-style trajectory with detected phases as shaded regions + boundary lines."""
    x, zero_at = axis_positions(steps, log_x)
    figure = go.Figure(go.Scatter(x=x, y=values, mode="lines", line=dict(color=PALETTE[0], width=2),
                                  name=label, customdata=steps,
                                  hovertemplate="step %{customdata}<br>%{y}<extra></extra>"))
    for index, (start, end) in enumerate(_segments(breaks)):
        figure.add_vrect(x0=x[start], x1=x[min(end, len(x)) - 1], line_width=0,
                         fillcolor=_rgba(PALETTE[index % len(PALETTE)], .08), layer="below")
        if 0 < end < len(x):
            figure.add_vline(x=x[end - 1], line_dash="dot", line_color=MUTED)
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text=label)
    _theme(figure, f"RQ3 — training phases in {label}")
    figure.update_layout(height=420)
    return figure


def rq3_strips(strip_breaks, steps, log_x=True):
    """Compact comparison: one thin strip per signal, phases coloured, x aligned across strips."""
    x, zero_at = axis_positions(steps, log_x)
    labels = list(strip_breaks)
    figure = go.Figure()
    for row, label in enumerate(labels):
        for index, (start, end) in enumerate(_segments(strip_breaks[label])):
            figure.add_shape(type="rect", x0=x[start], x1=x[min(end, len(x)) - 1], y0=row, y1=row + .85,
                             line_width=0, fillcolor=_rgba(PALETTE[index % len(PALETTE)], .55), layer="below")
    figure.add_trace(go.Scatter(x=x, y=[0] * len(x), mode="markers", marker=dict(opacity=0),
                                hoverinfo="skip", showlegend=False))
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888")
    figure.update_yaxes(tickmode="array", tickvals=[r + .42 for r in range(len(labels))], ticktext=labels,
                        range=[0, max(1, len(labels))])
    _theme(figure, "RQ3 — phase boundaries aligned across signals")
    figure.update_layout(height=120 + 40 * len(labels), margin=dict(l=160, r=20, t=50, b=50))
    return figure


def rq3_regimes(steps, values, states, label, log_x=True):
    """Trajectory with an HMM regime ribbon beneath it (colour = most likely recurring state)."""
    x, zero_at = axis_positions(steps, log_x)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.8, .2], vertical_spacing=.04,
                           subplot_titles=(f"{label} with HMM regimes", "most likely regime"))
    figure.add_trace(go.Scatter(x=x, y=values, mode="lines", line=dict(color=INK, width=1.6),
                                name=label, customdata=steps,
                                hovertemplate="step %{customdata}<br>%{y}<extra></extra>"), row=1, col=1)
    states = list(states)
    xs = x[1:] if len(x) == len(states) + 1 else x[:len(states)]
    figure.add_trace(go.Scatter(x=xs, y=[1] * len(states), mode="markers",
                                marker=dict(size=12, symbol="square", color=states, colorscale="Viridis"),
                                customdata=states, hovertemplate="step regime %{customdata}<extra></extra>",
                                showlegend=False), row=2, col=1)
    figure.update_xaxes(type="log" if log_x else "linear", row=2, col=1,
                        title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", row=1, col=1)
    figure.update_yaxes(visible=False, row=2, col=1)
    _theme(figure, f"RQ3 — recurring regimes in {label}")
    figure.update_layout(height=480)
    return figure


def _runs(labels):
    """Maximal runs of equal label -> list of (start, end_inclusive, label); None labels are skipped."""
    spans, start = [], 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            if labels[start] is not None:
                spans.append((start, index - 1, labels[start]))
            start = index
    return spans


def rq3_phase_plot(steps, values, labels, label, method_label, log_x=True, dark=False):
    """RQ3 first plot: one selected signal with its detected phases/regimes shaded behind the line.

    Works for any detector: change-point segments shade as distinct consecutive colours, HMM regimes
    reuse a colour whenever a state recurs (so a late phase can match an early one)."""
    x, zero_at = axis_positions(steps, log_x)
    ink = INK_DARK if dark else INK
    palette = PALETTE_DARK if dark else PALETTE
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=values, mode="lines", line=dict(color=ink, width=1.8), legendgroup=label,
                                  name=label, customdata=steps,
                                  hovertemplate="step %{customdata}<br>%{y}<extra></extra>"))
    for start, end, lab in _runs(labels):
        figure.add_vrect(x0=x[start], x1=x[end], line_width=0,
                         fillcolor=_rgba(palette[int(lab) % len(palette)], .16), layer="below")
        if end + 1 < len(x):
            figure.add_vline(x=x[end], line_dash="dot", line_color=MUTED)
    figure.update_xaxes(type="log" if log_x else "linear", title_text="training step" + (" (log scale)" if log_x else ""))
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text=label)
    _theme(figure, f"RQ3 — phases in {label} ({method_label})")
    figure.update_layout(height=450, legend=dict(orientation="h", y=-.2))
    return apply_dark(figure) if dark else figure


def _discrete_scale(n, dark):
    """Step colorscale mapping integer phase ids 0..n-1 to distinct, recycled palette colours."""
    palette = PALETTE_DARK if dark else PALETTE
    n = max(1, n)
    scale = []
    for index in range(n):
        color = palette[index % len(palette)]
        scale += [[index / n, color], [(index + 1) / n, color]]
    return scale


def rq3_phase_grid_task(task, rows, steps, method_label, dark=False):
    """RQ3 aligned-phase map for one task: rows = model×signal, x = step, colour = phase/regime id.

    Colour changes along a row mark phase boundaries (change-point methods) or regime switches (HMM);
    rows are grouped by model size so boundaries can be compared across signals and sizes at a glance."""
    title = f"RQ3 — phase map · {task} ({method_label})"
    figure = go.Figure()
    if not rows or not steps:
        figure.add_annotation(text="No signals for this selection", showarrow=False,
                              x=.5, y=.5, xref="paper", yref="paper")
        _theme(figure, title)
        return apply_dark(figure) if dark else figure
    z = [[math.nan if v is None else v for v in row["labels"]] for row in rows]
    y = [f"{_size_label(row['model'])} · {row['signal']}" for row in rows]
    top = max([v for row in z for v in row if v == v] + [0])
    figure.add_trace(go.Heatmap(z=z, x=[str(s) for s in steps], y=y, zmin=-.5, zmax=top + .5,
        colorscale=_discrete_scale(int(top) + 1, dark), showscale=False,
        hovertemplate="%{y}<br>step %{x}: phase %{z}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="training step (recorded checkpoints)")
    figure.update_yaxes(autorange="reversed")
    for index in range(1, len(rows)):
        if rows[index]["model"] != rows[index - 1]["model"]:
            figure.add_hline(y=index - .5, line_color=MUTED, line_width=1, opacity=.5)
    _theme(figure, title)
    figure.update_layout(height=max(360, 13 * len(rows) + 150), margin=dict(l=230, r=20, t=50, b=60))
    return apply_dark(figure) if dark else figure


def rq3_joint_grid_task(task, rows, steps, method_label, dark=False, coverage=None):
    """RQ3 joint-phase map for one task: ONE shared segmentation fit across all model sizes at once,
    rows = signal (model-free), x = step, colour = shared phase/regime id.

    A colour change along a row marks a boundary shared across sizes — contrast with the per-model map
    above to see which sizes diverge. `coverage` (models included, common-step count, truncated runs)
    is surfaced as a subtitle so the intersection-limited step axis is read honestly."""
    title = f"RQ3 — joint phase map (all sizes) · {task} ({method_label})"
    figure = go.Figure()
    if not rows or not steps:
        figure.add_annotation(text="No overlapping steps across sizes for this selection", showarrow=False,
                              x=.5, y=.5, xref="paper", yref="paper")
        _theme(figure, title)
        return apply_dark(figure) if dark else figure
    z = [[math.nan if v is None else v for v in row["labels"]] for row in rows]
    y = [row["signal"] for row in rows]
    top = max([v for row in z for v in row if v == v] + [0])
    figure.add_trace(go.Heatmap(z=z, x=[str(s) for s in steps], y=y, zmin=-.5, zmax=top + .5,
        colorscale=_discrete_scale(int(top) + 1, dark), showscale=False,
        hovertemplate="%{y}<br>step %{x}: phase %{z}<extra></extra>"))
    figure.update_xaxes(type="category", title_text="training step (steps common to all sizes)")
    figure.update_yaxes(autorange="reversed")
    _theme(figure, title)
    if coverage:
        note = (f"joint fit over {len(coverage['models'])} sizes · {coverage['n_common']} of "
                f"{coverage.get('max_steps', coverage['n_common'])} steps shared (intersection)")
        if coverage.get("limiting"):
            counts = coverage.get("step_counts", {})
            note += " · limited by short runs: " + ", ".join(
                f"{_size_label(m)} ({counts.get(m, '?')})" for m in coverage["limiting"])
        figure.add_annotation(text=note, showarrow=False, xref="paper", yref="paper", x=0, y=1.02,
                              xanchor="left", yanchor="bottom", font=dict(size=10, color=MUTED_DARK if dark else MUTED))
    figure.update_layout(height=max(300, 18 * len(rows) + 160), margin=dict(l=230, r=20, t=64, b=60))
    return apply_dark(figure) if dark else figure


def _short_step(step):
    return f"{step // 1000}k" if step >= 1000 else str(step)


def rq3_universal_cut(universal, log_x=True, dark=False):
    """RQ3 universal cut: the consensus phases shaded on the training axis, with the behavioral score
    (or first signal) drawn for reference and a consensus count at each boundary (how many signals
    independently break there)."""
    title = "RQ3 — universal cut: one consensus segmentation across all signals"
    phases, steps = universal["phases"], universal["steps"]
    if not phases:
        figure = empty(title, "Could not segment this setting jointly (too few shared checkpoints)")
        return apply_dark(figure) if dark else figure
    palette = PALETTE_DARK if dark else PALETTE
    ink, muted = (INK_DARK, MUTED_DARK) if dark else (INK, MUTED)
    x, zero_at = axis_positions(steps, log_x)
    ref = universal["reference"]
    figure = go.Figure()
    for phase in phases:
        figure.add_vrect(x0=x[phase["start_index"]], x1=x[phase["end_index"]], line_width=0, layer="below",
                         fillcolor=_rgba(palette[phase["id"] % len(palette)], .10))
    figure.add_trace(go.Scatter(x=x, y=ref["values"], mode="lines", line=dict(color=ink, width=2),
                                customdata=steps, name=ref["label"],
                                hovertemplate="step %{customdata}<br>" + ref["label"] + " %{y:.3f}<extra></extra>"))
    consensus = {c["index"]: c for c in universal["consensus"]}
    for phase in phases[1:]:
        figure.add_vline(x=x[phase["start_index"]], line=dict(color=muted, width=1.2, dash="dash"))
        c = consensus.get(phase["start_index"])
        if c:
            figure.add_annotation(x=x[phase["start_index"]], y=1, yref="paper", yanchor="bottom",
                                  showarrow=False, text=f"{c['n']}/{c['total']}",
                                  font=dict(family=SANS, size=10, color=muted))
    figure.update_xaxes(type="log" if log_x else "linear",
                        title_text="training step" + (" (log scale)" if log_x else ""))
    # Pin the range to the real step span: Plotly's log auto-range can otherwise blow the axis out
    # to absurd decades for some settings. Steps never exceed the last checkpoint, so this is exact.
    positive = [s for s in steps if s > 0]
    if positive:
        low = (zero_at if zero_at is not None else min(positive)) * .6
        figure.update_xaxes(range=[math.log10(low), math.log10(max(positive) * 1.4)] if log_x
                            else [min(steps) - 1, max(steps) * 1.02])
    if zero_at is not None:
        figure.add_vline(x=zero_at, line_dash="dot", line_color="#888", annotation_text=INIT_LABEL)
    figure.update_yaxes(title_text=ref["label"])
    _theme(figure, title)
    figure.update_layout(height=320, showlegend=False, margin=dict(l=60, r=20, t=74, b=44))
    return apply_dark(figure) if dark else figure


def rq3_trend_matrix(universal, dark=False):
    """RQ3 signal × universal-phase trend matrix: each cell is ↑ rising / ↓ falling / → flat for that
    signal within that phase, grouped by family. Scan a column for the phase's fingerprint."""
    phases = universal["phases"]
    if not phases:
        return html.Div("No universal phases for this setting.", className="note")
    border = GRID_DARK if dark else GRID
    muted = MUTED_DARK if dark else MUTED
    ink = INK_DARK if dark else INK
    palette = PALETTE_DARK if dark else PALETTE
    glyphs = {"up": ("↑", palette[0], "rising"), "down": ("↓", palette[3], "falling"),
              "flat": ("→", muted, "flat")}
    base_td = {"padding": "4px 9px", "fontSize": "12px", "textAlign": "center",
               "border": f"1px solid {border}", "whiteSpace": "nowrap"}
    head = {**base_td, "fontFamily": SANS, "color": muted, "fontWeight": "600"}
    head1 = [html.Th("Signal", style={**head, "textAlign": "left"})]
    for index, phase in enumerate(phases, 1):
        span = html.Span(f"{_short_step(phase['start_step'])}–{_short_step(phase['end_step'])}",
                         style={"display": "block", "fontWeight": "400", "fontSize": "10px",
                                "fontFamily": "ui-monospace, Menlo, monospace"})
        head1.append(html.Th([f"Phase {index}", span], style=head))

    by_group = {}
    for row in universal["signals"]:
        by_group.setdefault(row["group"], []).append(row)
    body = []
    for group in ("Behavior", "Graph topology", "Centrality", "Hub dynamics"):
        rows = by_group.get(group)
        if not rows:
            continue
        body.append(html.Tr(html.Td(group, colSpan=len(phases) + 1, style={
            **base_td, "textAlign": "left", "fontWeight": "600", "color": muted, "fontSize": "10.5px",
            "textTransform": "uppercase", "letterSpacing": ".03em", "backgroundColor": _rgba(muted, .08)})))
        for row in rows:
            tds = [html.Td(row["name"], style={**base_td, "textAlign": "left", "fontWeight": "600", "color": ink})]
            for index, trend in enumerate(row["trends"], 1):
                direction = trend["direction"]
                if direction is None:
                    tds.append(html.Td("·", title="undefined in this phase", style={**base_td, "color": muted}))
                    continue
                glyph, color, word = glyphs[direction]
                background = "transparent" if direction == "flat" else _rgba(color, .12)
                tds.append(html.Td(glyph, title=f"{row['name']} · Phase {index}: {word} "
                                   f"({trend['delta']:+.2f} z)", style={**base_td, "color": color,
                                   "backgroundColor": background, "fontSize": "15px", "fontWeight": "700"}))
            body.append(html.Tr(tds))
    table = html.Table([html.Thead(html.Tr(head1)), html.Tbody(body)],
                       style={"borderCollapse": "collapse", "fontFamily": SANS})
    caption = html.Div([
        f"{universal['n_fit']} of {universal['n_signals']} signals drove the joint fit · ",
        html.Span("↑ rising", style={"color": palette[0]}), " · ",
        html.Span("↓ falling", style={"color": palette[3]}), " · ",
        html.Span("→ flat", style={"color": muted}),
        " · direction = z-scored (last third − first third) within the phase; hover for magnitude.",
    ], className="note")
    return html.Div([caption, html.Div(table, style={"overflowX": "auto", "maxWidth": "100%"})])


def edge_difference(first, second):
    """Edges at checkpoint A versus B, keyed by directed endpoint identity."""
    a = first.set_index(["source", "target"]).strength
    b = second.set_index(["source", "target"]).strength
    keys = sorted(set(a.index) | set(b.index))
    rows = []
    for key in keys:
        in_a, in_b = key in a.index, key in b.index
        rows.append({"source": key[0], "target": key[1], "strength_a": a.get(key) if in_a else None,
                     "strength_b": b.get(key) if in_b else None,
                     "change": "both" if in_a and in_b else "only_a" if in_a else "only_b",
                     "strength": float(b.get(key) if in_b else a.get(key))})
    return pd.DataFrame(rows, columns=["source", "target", "strength_a", "strength_b", "change", "strength"])
