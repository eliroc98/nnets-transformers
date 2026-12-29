"""Assemble precomputed feature tables and run the light per-setting RQ statistics.

Kept out of app.py so the orchestration is testable and the callbacks stay thin. Every read goes
through the bounded Repository.select; the heavy per-step aggregation was done offline by
scripts/build_features.py, so these functions only touch compact trajectories.
"""
import functools
import itertools
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nnets_transformer.analysis import timeseries as ts
from nnets_transformer.analysis.longitudinal import jaccard, elbow_index, ELBOW_QUANTILE
from .state import score_column, score_signal

GRAPH_FEATURES = ["active_nodes", "num_edges", "density", "admissible_density"]
# Centrality summaries lifted into the topology design matrix (one regressor/series each).
CENTRALITY_STATS = ("mean", "median")
PHASE_SIGNALS = ("behavioral score", "edges", "density", "hub turnover")
# Centrality metrics produced by the influence-v2 pipeline (fixed set); used to enumerate signals.
CENTRALITY_METRICS = ("betweenness", "closeness_in", "closeness_out", "in_strength", "out_strength", "pagerank")
# Every signal the phase analysis can segment: behavioral + the same coefficients used elsewhere.
PHASE_SIGNAL_NAMES = ["behavioral score", *GRAPH_FEATURES,
                      *[f"{metric} ({stat})" for metric in CENTRALITY_METRICS for stat in CENTRALITY_STATS]]
# Change-point / regime detectors the user can switch between in the RQ3 tab.
PHASE_METHODS = [
    {"label": "PELT (rbf)", "value": "pelt_rbf"},
    {"label": "PELT (l2)", "value": "pelt_l2"},
    {"label": "PELT (rbf, log)", "value": "pelt_rbf_log"},
    {"label": "Binseg (k)", "value": "binseg"},
    {"label": "HMM (k states)", "value": "hmm"},
]
PHASE_METHOD_LABELS = {method["value"]: method["label"] for method in PHASE_METHODS}
# Canonical task order for the cross-model/task grids (fallback: alphabetical).
TASK_ORDER = ("induction", "ioi", "greater_than", "sva", "gendered_pronoun")


def model_size_key(model):
    """Order Pythia-style ids by parameter count (14m < 1.4b < 12b), not lexically."""
    short = str(model).split("/")[-1].lower()
    match = re.search(r"([\d.]+)\s*([mb])", short)
    if not match:
        return (1, 0.0, short)
    return (0, float(match.group(1)) * (1000 if match.group(2) == "b" else 1), short)


def task_key(task):
    task = str(task)
    return (TASK_ORDER.index(task) if task in TASK_ORDER else len(TASK_ORDER), task)


# Hub predictors folded into the combined topology+hub regression, all on the default elbow top-k hub
# set. Two blocks: the turnover (churn) of each centrality, and the hub-set composition (the fraction
# of hub members of each component type) for each centrality. Named so they sort after topology.
HUB_CHURN_PREFIX = "hub churn"
HUB_COMP_PREFIX = "hub comp"


def hub_churn_name(metric):
    return f"{HUB_CHURN_PREFIX}: {metric}"


def hub_comp_name(metric, component_type):
    return f"{HUB_COMP_PREFIX}: {metric}/{component_type}"


HUB_CHURN_NAMES = [hub_churn_name(metric) for metric in CENTRALITY_METRICS]


def is_hub_predictor(name):
    return name.startswith(f"{HUB_CHURN_PREFIX}: ") or name.startswith(f"{HUB_COMP_PREFIX}: ")


def predictor_key(name):
    """Group predictors so each coefficient type is adjacent: graph features first (in their canonical
    order), then centrality mean/median side by side, then the hub-churn turnover of each centrality,
    then the hub composition (centrality, then component type). Every block keeps the fixed centrality
    order so coefficients of the same kind line up across equations and tables."""
    if name in GRAPH_FEATURES:
        return (0, GRAPH_FEATURES.index(name), "", 0)
    if name.startswith(f"{HUB_CHURN_PREFIX}: "):
        metric = name.split(": ", 1)[1]
        index = CENTRALITY_METRICS.index(metric) if metric in CENTRALITY_METRICS else len(CENTRALITY_METRICS)
        return (2, index, metric, 0)
    if name.startswith(f"{HUB_COMP_PREFIX}: "):
        metric, _, component_type = name.split(": ", 1)[1].partition("/")
        index = CENTRALITY_METRICS.index(metric) if metric in CENTRALITY_METRICS else len(CENTRALITY_METRICS)
        return (3, index, component_type, 0)
    base, _, rest = name.partition(" (")
    stat = rest.rstrip(")")
    return (1, 0, base, {"mean": 0, "median": 1}.get(stat, 2))


def order_predictors(names):
    return sorted(dict.fromkeys(names), key=predictor_key)


# Metrics that equal another one up to a constant factor on a fixed component inventory, so they have
# the same correlation with anything: both densities are edge counts over a constant, and every edge
# adds its weight once to the total in-strength and once to the total out-strength.
DUPLICATE_METRICS = {"density": "num_edges", "admissible_density": "num_edges",
                     "out_strength (mean)": "in_strength (mean)"}


def distinct_metrics(names):
    """Ordered metric names without those duplicating another metric that is present."""
    present = set(names)
    return [name for name in order_predictors(names) if DUPLICATE_METRICS.get(name) not in present]


# Metrics the lag detail plot can show (mean PageRank is 1/n by definition, so it never varies).
LAG_METRICS = [name for name in distinct_metrics(
    [*GRAPH_FEATURES, *(f"{metric} ({stat})" for metric in CENTRALITY_METRICS for stat in CENTRALITY_STATS)])
    if name != "pagerank (mean)"]


def _features(repository, export_id, trajectory_id, threshold, score="margin"):
    frame = repository.select(export_id, "trajectory_features", trajectory_id, threshold=threshold)
    if frame.empty:
        return frame
    frame = frame.sort_values("step")
    # The selected capability axis is served by aliasing its column into oriented_clean_score, so every
    # downstream RQ reader (regression target, lead-lag input, phase signal) uses it with no other change.
    # An export without that score gets NaN, never another score: readers then leave it out.
    column = score_column(score)
    return frame.assign(oriented_clean_score=frame[column] if column in frame.columns else np.nan)


def _has_values(values):
    return bool(np.isfinite(np.asarray(values, dtype=float)).any())


def _cross_correlation(x, y, max_lag, method):
    """ts.cross_correlation, but undefined (NaN, not 0) when either series never varies."""
    out = ts.cross_correlation(x, y, max_lag, method)
    if ts.is_constant(x, method) or ts.is_constant(y, method):
        nan = float("nan")
        out.update(values=[nan] * len(out["lags"]), lag0=nan, peak_value=nan)
    return out


def _match_trajectory(repository, export_id, replacement, graph_version, resolution):
    """The trajectory in another export matching this ablation, graph version and resolution, or None."""
    traj = repository.trajectories(export_id)
    key = "replacement_condition" if "replacement_condition" in traj else "replacement"
    match = traj[(traj[key] == replacement) & (traj.get("graph_version") == graph_version)
                 & (traj.get("resolution") == resolution)]
    return match.trajectory_id.iloc[0] if not match.empty else None


def topology_columns(tf, mf, stats=CENTRALITY_STATS):
    """Graph-level features + per-centrality-metric mean and median, each reindexed onto the
    behavioral steps. `median` is only present once the feature tables have been rebuilt; it is
    skipped gracefully on older exports that predate the column."""
    steps = tf.step.tolist()
    base = tf.set_index("step")
    columns = {name: base[name].reindex(steps).to_numpy(float) for name in GRAPH_FEATURES if name in base}
    if not mf.empty:
        for stat in stats:
            if stat not in mf.columns:
                continue
            pivot = mf.pivot_table(index="step", columns="metric", values=stat, aggfunc="first")
            for metric in pivot.columns:
                columns[f"{metric} ({stat})"] = pivot[metric].reindex(steps).to_numpy(float)
    return steps, columns


def latest_full_exports(repository, collection="full"):
    """One export per (model, task), keeping the most recently written one.

    The grid tabs would otherwise list a model twice when an export was regenerated (two export
    ids resolve to the same model/task). Manifests carry no timestamp, so recency is the manifest
    file's mtime. Falls back to every export if the `full` collection is empty.
    """
    frame = repository.exports_frame()
    subset = frame[frame.collection == collection].copy()
    if subset.empty:
        subset = frame.copy()

    def mtime(export_id):
        try:
            return os.path.getmtime(Path(repository.entry(export_id)["path"]) / "manifest.json")
        except OSError:
            return 0.0

    subset["_mtime"] = subset.export_id.map(mtime)
    subset = subset.sort_values("_mtime").drop_duplicates(["model", "task"], keep="last")
    return subset.drop(columns="_mtime").reset_index(drop=True)


def _representative_trajectory(repository, export_id, replacement):
    """The trajectory in `export_id` for the globally-selected ablation, or None when it has none."""
    return _replacements(repository, export_id).get(replacement)


def _each_setting(repository, replacement, read):
    """[(export row, trajectory id, read(export_id, trajectory_id))] of every setting that has the
    replacement, in the order of latest_full_exports. Nearly all the time goes into reading files,
    which runs outside the interpreter lock, so a few settings are read at once."""
    found = [(row, _representative_trajectory(repository, row.export_id, replacement))
             for row in latest_full_exports(repository).itertuples()]
    found = [(row, tid) for row, tid in found if tid is not None]
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda item: read(item[0].export_id, item[1]), found))
    return [(row, tid, value) for (row, tid), value in zip(found, values)]


def missing_data(repository, export_id, trajectory_id, threshold, replacement, score):
    """Settings the RQ plots leave out because they lack the selected replacement or score.

    Returns {"selected": the selected setting lacks the score, "replacement": [(task, model)] without
    the ablation, "score": [(task, model)] without the score, "settings": all grid (task, model)}."""
    out = {"selected": False, "replacement": [], "score": [], "settings": []}

    def lacks_score(eid, tid):
        """None when there are no feature rows at this threshold (nothing to say about the score)."""
        if not repository.available(eid, "trajectory_features"):
            return None
        tf = _features(repository, eid, tid, threshold, score)
        return None if tf.empty else not _has_values(tf.oriented_clean_score)

    out["selected"] = bool(lacks_score(export_id, trajectory_id))
    for row in latest_full_exports(repository).itertuples():
        setting = (row.task, row.model)
        out["settings"].append(setting)
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            out["replacement"].append(setting)
        elif lacks_score(row.export_id, tid):
            out["score"].append(setting)
    for key in ("replacement", "score"):
        out[key].sort(key=lambda tm: (model_size_key(tm[1]), task_key(tm[0])))
    return out


def _setting_columns(repository, export_id, trajectory_id, threshold, score="margin"):
    """(steps, oriented score, topology columns) for one setting, or None when unavailable."""
    tf = _features(repository, export_id, trajectory_id, threshold, score)
    if tf.empty:
        return None
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id,
                           threshold=threshold, quantile=.95)
    return _assemble_setting(tf, mf)


def _assemble_setting(tf, mf):
    """Regression inputs from one setting's feature rows at a single threshold."""
    steps, columns = topology_columns(tf, mf)
    if not columns:
        return None
    y = tf.set_index("step").oriented_clean_score.reindex(steps).to_numpy(float)
    live = float(tf.is_live.mean()) if "is_live" in tf else 1.0
    return {"steps": steps, "y": y, "columns": columns, "live": live}


def grid_system(repository, threshold, replacement, method="difference", max_lag=5, score="margin"):
    """RQ1 across the whole grid at one threshold/ablation.

    Runs the single topology→performance regression and the per-metric lead-lag cross-correlation
    for every (model, task) setting, so the dashboard can show one joint regression table (tasks ×
    sizes) and one lead-lag heatmap per task (sizes × metrics). Reads only the compact feature
    tables through the bounded Repository.select.
    """
    frame = latest_full_exports(repository)
    cells, names, lives = {}, [], []
    per_task, lags = {}, None
    for row in frame.itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        data = _setting_columns(repository, row.export_id, tid, threshold, score)
        if data is None or not _has_values(data["y"]):
            continue
        lives.append(data["live"])
        result = ts.standardized_ols(data["y"], data["columns"], method)
        finite = data["y"][np.isfinite(data["y"])]
        cells[(row.task, row.model)] = {
            "coef": dict(zip(result["names"], (float(c) for c in result["coef"]))),
            "t": dict(zip(result["names"], (float(t) for t in result["t"]))),
            "status": dict(zip(result["names"], result.get("status", []))),
            "adj_r2": result["adj_r2"], "n": result["n"], "rank": result.get("rank"),
            # Behavioral competence of the setting (oriented clean score, higher = better): used to
            # ask whether topology explains behavior better in stronger models (fit_quality).
            "init_score": float(finite[0]) if finite.size else float("nan"),
            "final_score": float(finite[-1]) if finite.size else float("nan")}
        names.extend(result["names"])
        entries = per_task.setdefault(row.task, [])
        for name, series in data["columns"].items():
            cc = _cross_correlation(series, data["y"], max_lag, method)
            lags = cc["lags"]
            entries.append({"model": row.model, "metric": name,
                            "values": cc["values"], "band": cc["band"]})
    predictors = order_predictors(names)
    models = sorted({model for _, model in cells}, key=model_size_key)
    tasks = sorted(per_task, key=task_key)
    for task in tasks:
        per_task[task] = sorted(per_task[task],
                                key=lambda e: (model_size_key(e["model"]), predictor_key(e["metric"])))
    regression = {"cells": cells, "models": models, "tasks": sorted({t for t, _ in cells}, key=task_key),
                  "predictors": predictors, "n_settings": len(cells),
                  "live": float(np.mean(lives)) if lives else 1.0}
    crosscorr = {"tasks": tasks, "lags": lags or [], "per_task": per_task}
    return {"regression": regression, "crosscorr": crosscorr}


def _elbow_churn_series(repository, export_id, trajectory_id, threshold):
    """{hub-churn predictor name: pd.Series indexed by step} using the parameter-free elbow top-k hub
    set, one series per centrality metric. Churn is undefined at the first checkpoint and wherever
    consecutive elbow sets are empty (a flat centrality), so those steps are NaN and dropped later."""
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id,
                           threshold=threshold, quantile=ELBOW_QUANTILE)
    if mf.empty:
        return {}
    return {hub_churn_name(metric): group.sort_values("step").set_index("step").churn
            for metric, group in mf.groupby("metric")}


def _elbow_composition_series(repository, export_id, trajectory_id, threshold):
    """{hub-composition predictor name: pd.Series indexed by step} on the elbow top-k hub set: for each
    centrality, the fraction of hub members of each component type over training. A type absent from
    the hub set at a step is a real 0 fraction; a step with no hub members at all has no row and is
    left undefined (NaN), dropped later. The type fractions sum to 1 per metric/step, so one per metric
    is collinear by construction — standardized_ols prunes it rather than this loader."""
    comp = repository.select(export_id, "hub_composition", trajectory_id,
                             threshold=threshold, quantile=ELBOW_QUANTILE)
    return _composition_series(comp)


def _composition_series(comp):
    """{hub-composition predictor name: fraction by step} from hub_composition rows of one setting."""
    if comp.empty:
        return {}
    out = {}
    for metric, group in comp.groupby("metric"):
        pivot = group.pivot_table(index="step", columns="type", values="fraction", aggfunc="first").fillna(0.0)
        for component_type in pivot.columns:
            out[hub_comp_name(metric, component_type)] = pivot[component_type]
    return out


def _hub_series(repository, export_id, trajectory_id, threshold):
    """All elbow-top-k hub predictor series for one setting: churn (per centrality) + composition
    (per centrality, per component type), keyed by their predictor names."""
    return {**_elbow_churn_series(repository, export_id, trajectory_id, threshold),
            **_elbow_composition_series(repository, export_id, trajectory_id, threshold)}


def _topology_hub_columns(repository, export_id, trajectory_id, threshold, score="margin"):
    """(y, columns, steps, live) for the combined topology+hub regression of one setting, or None.

    The design matrix is the RQ1 topology block plus the elbow top-k hub blocks — churn per centrality
    and the hub-set composition (component-type fractions) per centrality — aligned on the checkpoints
    where the score and every retained predictor are all defined (predictors undefined at every step
    are dropped; the churn's first-checkpoint and flat-centrality gaps, and empty-hub steps, are
    dropped as shared missing rows). Columns keep topology first, then churn, then composition."""
    data = _setting_columns(repository, export_id, trajectory_id, threshold, score)
    if data is None or not _has_values(data["y"]):
        return None
    design = _join_hub(data["steps"], data["y"], data["columns"],
                       _hub_series(repository, export_id, trajectory_id, threshold))
    return None if design is None else {**design, "live": data["live"]}


def _join_hub(steps, y, columns, hub):
    """{y, columns, steps} of the topology block plus {predictor: hub series by step} (churn and
    composition), on the checkpoints where everything is defined, or None when too few are left."""
    frame = pd.DataFrame(dict(columns), index=steps)
    frame.insert(0, "__y__", y)
    for name, series in hub.items():
        frame[name] = series.reindex(steps)
    frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="any")  # shared defined checkpoints
    if "__y__" not in frame or len(frame) < 5:
        return None
    y = frame.pop("__y__").to_numpy(float)
    columns = {name: frame[name].to_numpy(float) for name in order_predictors(frame.columns)}
    return {"y": y, "columns": columns, "steps": frame.index.tolist()}


def relative_weights(result, columns, method):
    """{kept predictor: its part of R²} of one standardized_ols result, by Johnson's relative weights.

    The predictors are replaced by the closest set of uncorrelated variables, whose parts of R² are
    unambiguous, and each part is handed back in proportion to the squared correlations between the two
    sets. Unlike beta * correlation the parts are never negative, so they stack; they sum to the R² of
    the fit. Empty when nothing was fitted."""
    kept, y = result["kept"], result["y"]
    if not kept:
        return {}
    design = np.column_stack([ts._standardize(ts.prewhiten(columns[name], method)[:len(y)]) for name in kept])
    values, vectors = np.linalg.eigh(design.T @ design / len(y))
    values = np.maximum(values, 0)
    root = (vectors * np.sqrt(values)) @ vectors.T  # correlation of each predictor with each uncorrelated one
    beta = np.linalg.pinv(root, hermitian=True) @ (design.T @ y / len(y))
    return dict(zip(kept, (float(v) for v in root ** 2 @ beta ** 2)))


def grid_topology_hub(repository, threshold, replacement, method="ar1", max_lag=10, score="margin"):
    """RQ1b across the grid: one standardized regression of the score on topology, hub turnover AND
    hub composition, plus the per-predictor lead-lag cross-correlation of each predictor with the
    score so the dashboard can show one combined lead-lag timing plot spanning all families.

    Identical per-setting machinery to grid_system, but the design matrix also carries the elbow
    top-k churn of every centrality. standardized_ols drops constant or collinear predictors and
    reports a per-predictor status, so the dashboard shows a coefficient that was excluded because it
    never varied ('constant') rather than silently omitting it. Returns the grid_system-shaped dict."""
    cells, names, lives = {}, [], []
    per_task, lags = {}, None
    for row, _, data in _each_setting(
            repository, replacement,
            lambda export_id, tid: _topology_hub_columns(repository, export_id, tid, threshold, score)):
        if data is None:
            continue
        lives.append(data["live"])
        result = ts.standardized_ols(data["y"], data["columns"], method)
        finite = data["y"][np.isfinite(data["y"])]
        cells[(row.task, row.model)] = {
            "coef": dict(zip(result["names"], (float(c) for c in result["coef"]))),
            "t": dict(zip(result["names"], (float(t) for t in result["t"]))),
            "status": dict(zip(result["names"], result.get("status", []))),
            "weights": relative_weights(result, data["columns"], method),
            "adj_r2": result["adj_r2"], "n": result["n"], "rank": result.get("rank"),
            "init_score": float(finite[0]) if finite.size else float("nan"),
            "final_score": float(finite[-1]) if finite.size else float("nan")}
        names.extend(result["names"])
        entries = per_task.setdefault(row.task, [])
        for name, series in data["columns"].items():
            cc = _cross_correlation(series, data["y"], max_lag, method)
            lags = cc["lags"]
            entries.append({"model": row.model, "metric": name,
                            "values": cc["values"], "band": cc["band"]})
    tasks = sorted(per_task, key=task_key)
    for task in tasks:
        per_task[task] = sorted(per_task[task],
                                key=lambda e: (model_size_key(e["model"]), predictor_key(e["metric"])))
    regression = {"cells": cells, "models": sorted({m for _, m in cells}, key=model_size_key),
                  "tasks": sorted({t for t, _ in cells}, key=task_key),
                  "predictors": order_predictors(names), "n_settings": len(cells),
                  "live": float(np.mean(lives)) if lives else 1.0}
    crosscorr = {"tasks": tasks, "lags": lags or [], "per_task": per_task}
    return {"regression": regression, "crosscorr": crosscorr}


def topology_hub_coefficients(repository, scores=("margin",), methods=("ar1",), progress=None):
    """Kept coefficients + per-fit quality of the grid_topology_hub regression at EVERY threshold and
    replacement.

    Returns {"pooled": {(score, method): {"coefs": {predictor: array}, "t": {predictor: array},
    "settings": {predictor: [(task, model)]}, "n_fits", "n_settings", "n_thresholds", "n_replacements"}},
    "fits": [{"task", "model", "threshold", "replacement", "score", "method", "adj_r2", "n", "live"}],
    "contribution_sd": {(score, method, replacement): {(task, model): {predictor: SD over thresholds of its
    contribution to R²}}}} (contributions as in coefficient_contributions, where the predictor was kept).
    The `fits` records back the Regression tab's fit-vs-{threshold,replacement,task,score} panels.
    Reads each trajectory once. `progress(done, total)` is called after each one."""
    todo = [(row.task, row.model, row.export_id, name, tid)
            for row in latest_full_exports(repository).itertuples()
            for name, tid in _replacements(repository, row.export_id).items()]
    found = {(score, method): [] for score in scores for method in methods}
    records, contribution_sd = [], {}
    for done, (task, model, export_id, replacement, tid) in enumerate(todo, 1):
        designs = _threshold_designs(repository, export_id, tid)
        hub = {}
        if designs:
            table = repository.churn_by_threshold(export_id, tid, ELBOW_QUANTILE)
            for (threshold, metric), group in table.groupby(["threshold", "metric"]):
                hub.setdefault(float(threshold), {})[hub_churn_name(metric)] = group.set_index("step").churn
            comp = repository.composition_by_threshold(export_id, tid, ELBOW_QUANTILE)
            for threshold, group in comp.groupby("threshold"):
                hub.setdefault(float(threshold), {}).update(_composition_series(group))
        contributions = {}
        for threshold, rows, columns in designs:
            live = float(rows.is_live.mean()) if "is_live" in rows else 1.0
            for score in scores:
                column = score_column(score)
                if column not in rows.columns or not _has_values(rows[column]):
                    continue
                design = _join_hub(rows.step.tolist(), rows[column].to_numpy(float), columns,
                                   hub.get(threshold, {}))
                if design is None:
                    continue
                for method in methods:
                    result = ts.standardized_ols(design["y"], design["columns"], method)
                    records.append({"task": task, "model": model, "threshold": float(threshold),
                                    "replacement": replacement, "score": score, "method": method,
                                    "adj_r2": result["adj_r2"], "n": result["n"], "live": live})
                    if result["kept"]:
                        found[score, method].append(((task, model), threshold, replacement, result))
                        values = contributions.setdefault((score, method, replacement), {})
                        for name, value in _fit_contributions(result, design["columns"], method).items():
                            values.setdefault(name, []).append(value)
        for key, values in contributions.items():
            contribution_sd.setdefault(key, {})[task, model] = {
                name: float(np.std(v, ddof=1)) for name, v in values.items() if len(v) > 1}
        if progress is not None:
            progress(done, len(todo))
    return {"pooled": {key: _pool_coefficients(fits) for key, fits in found.items()}, "fits": records,
            "contribution_sd": contribution_sd}


def _fit_contributions(result, columns, method):
    """{kept predictor: standardized beta * lag-0 correlation with the score} of one standardized_ols
    result, with the same correlation as _cross_correlation."""
    y = result["y"]
    return {name: float(coef) * float(np.dot(ts._standardize(ts.prewhiten(columns[name], method))[:len(y)], y) / len(y))
            for name, coef in zip(result["names"], result["coef"]) if np.isfinite(coef)}


SIGNIFICANT_T = 2  # |t| above this counts as significant, as in the regression table


def _pool_coefficients(fits):
    """Pool [((task, model), threshold, replacement, standardized_ols result)], one weight per fit."""
    coefs, tstats, settings = {}, {}, {}
    for setting, _, _, result in fits:
        for name, coef, t in zip(result["names"], result["coef"], result["t"]):
            coefs.setdefault(name, []).append(coef)
            tstats.setdefault(name, []).append(t)
            settings.setdefault(name, []).append(setting)

    def magnitude(name):
        array = np.abs(np.asarray(coefs[name], dtype=float))
        return -float(np.nanmean(array)) if np.isfinite(array).any() else float("inf")

    def significant(name):
        return -int((np.abs(np.asarray(tstats[name], dtype=float)) > SIGNIFICANT_T).sum())

    # Most often significant first (number of fits, so that 1 of 1 does not outrank 8 of 33), then the
    # biggest mean |coefficient|; never-kept predictors last.
    names = sorted(coefs, key=lambda name: (significant(name), magnitude(name), predictor_key(name)))
    coefs = {name: np.asarray(coefs[name], dtype=float) for name in names}
    kept = {name: np.isfinite(coefs[name]) for name in names}
    return {"coefs": {name: coefs[name][kept[name]] for name in names},
            "t": {name: np.asarray(tstats[name], dtype=float)[kept[name]] for name in names},
            "settings": {name: [s for s, keep in zip(settings[name], kept[name]) if keep] for name in names},
            "n_fits": len(fits), "n_settings": len({fit[0] for fit in fits}),
            "n_thresholds": len({fit[1] for fit in fits}), "n_replacements": len({fit[2] for fit in fits})}


FIT_FACTORS = ("threshold", "replacement", "task", "score")


def fit_vs_factors(fits, score, method, threshold, replacement):
    """Adjusted R² of the combined fit by each factor, broken down per task, from the `fits` records.

    Returns {factor: {"labels", "tasks", "by_task": {task: [mean adj R² per label]}, "sd": {task: [SD over
    model sizes per label]}, "values": {task: [{model: adj R²} per label]}, "mean": [mean of the task means per label], "mean_sd": [SD of the task means]}}
    for FIT_FACTORS. SDs are sample SDs, NaN with fewer than two values.
    Each factor sweeps its own values while holding the other knobs at the selected setting (method
    always fixed; fit-vs-task holds all of threshold/replacement/score). Each per-(task, label) mean is
    over that task's model sizes with a defined fit (NaN adj R² -> 0 so degenerate sizes aren't
    flattered), so every plot is grouped by task like the size/performance view."""
    frame = pd.DataFrame(fits)
    if frame.empty:
        return {factor: {"labels": [], "tasks": [], "by_task": {}, "sd": {}, "values": {}, "mean": [], "mean_sd": []}
                for factor in FIT_FACTORS}
    frame = frame.assign(adj_r2=frame.adj_r2.where(np.isfinite(frame.adj_r2)))
    frame = frame[frame.method == method]
    holds = {"threshold": threshold, "replacement": replacement, "score": score}
    orders = {"threshold": sorted, "replacement": sorted, "score": sorted,
              "task": lambda values: sorted(values, key=task_key)}
    out = {}
    for factor in FIT_FACTORS:
        subset = frame
        for key, value in holds.items():
            if key != factor:
                subset = subset[subset[key] == value]
        labels = orders[factor](subset[factor].unique())
        tasks = sorted(subset.task.unique(), key=task_key)
        by_task, sd, per_model = {}, {}, {}
        for task in tasks:
            task_rows = subset[subset.task == task]
            row, spread, values = [], [], []
            for label in labels:
                per_size = task_rows[task_rows[factor] == label].groupby("model").adj_r2.mean().fillna(0.0)
                row.append(float(per_size.mean()) if len(per_size) else float("nan"))
                spread.append(float(per_size.std(ddof=1)) if len(per_size) > 1 else float("nan"))
                values.append({model: float(value) for model, value in per_size.items()})
            by_task[task], sd[task], per_model[task] = row, spread, values
        across = pd.DataFrame(by_task, index=range(len(labels)), dtype=float)  # labels x tasks
        out[factor] = {"labels": labels, "tasks": tasks, "by_task": by_task, "sd": sd, "values": per_model,
                       "mean": across.mean(axis=1).tolist(), "mean_sd": across.std(axis=1, ddof=1).tolist()}
    return out


def coefficient_contributions(grid):
    """Pratt decomposition of each setting's explained variance: contribution_i = standardized beta_i *
    corr(x_i, score), which sums to the setting's R². Uses the grid's lag-0 cross-correlations as the
    zero-order correlations. Returns {"overall": [(predictor, mean contribution)] ordered by
    contribution, "overall_sd": {predictor: SD over settings}} — which coefficients explain the most variance. A
    predictor left out of a setting's fit contributes 0 there, in both the mean and the SD."""
    regression, crosscorr = grid["regression"], grid["crosscorr"]
    lags = crosscorr.get("lags") or []
    zero = lags.index(0) if 0 in lags else (len(lags) // 2 if lags else 0)
    correlation = {}
    for task, entries in crosscorr["per_task"].items():
        for entry in entries:
            values = entry["values"]
            correlation[(task, entry["model"], entry["metric"])] = (
                values[zero] if values and zero < len(values) else float("nan"))
    totals = {}
    for (task, model), cell in regression["cells"].items():
        contributions = {}
        for predictor, coef in cell["coef"].items():
            r = correlation.get((task, model, predictor), float("nan"))
            if coef is not None and np.isfinite(coef) and np.isfinite(r):
                contributions[predictor] = float(coef) * float(r)
        for predictor, value in contributions.items():
            totals.setdefault(predictor, []).append(value)
    settings = max(1, len(regression["cells"]))
    filled = {predictor: np.array(values + [0.0] * (settings - len(values))) for predictor, values in totals.items()}
    overall = sorted(((predictor, float(values.mean())) for predictor, values in filled.items()),
                     key=lambda item: -item[1])
    overall_sd = {predictor: float(values.std(ddof=1)) if settings > 1 else float("nan")
                  for predictor, values in filled.items()}
    return {"overall": overall, "overall_sd": overall_sd}


def _significant(cell):
    return {name for name, t in cell["t"].items() if np.isfinite(t) and abs(t) > SIGNIFICANT_T}


def explained_shares(regression):
    """Split of each setting's explained variance (R² = 100%) over its significant predictors.

    Returns {"tasks", "models", "predictors": [significant in at least one setting], "settings": {(task,
    model): {"shares": {significant predictor: fraction of R²}, "rest": fraction of all the others, "coef",
    "t", "r2", "adj_r2", "n_kept"}}}. Settings without a fit are left out. From a grid_topology_hub regression."""
    settings = {}
    for key, cell in regression["cells"].items():
        weights = cell["weights"]
        r2 = sum(weights.values())
        if not weights or not r2 > 0:
            continue
        shares = {name: weights[name] / r2 for name in order_predictors(_significant(cell))}
        settings[key] = {"shares": shares, "rest": max(0.0, 1 - sum(shares.values())), "r2": r2,
                         "adj_r2": cell["adj_r2"], "n_kept": len(weights),
                         "coef": {name: cell["coef"][name] for name in shares},
                         "t": {name: cell["t"][name] for name in shares}}
    return {"tasks": regression["tasks"], "models": regression["models"], "settings": settings,
            "predictors": order_predictors(name for cell in settings.values() for name in cell["shares"])}


def _chance_jaccard(first, second, kept_first, kept_second):
    """Expected Jaccard similarity if each fit's significant predictors were drawn at random from the
    ones it kept, with the same numbers of them (exact, hypergeometric)."""
    return _chance_jaccard_of_sizes(len(first), len(second), len(kept_first), len(kept_second),
                                    len(kept_first & kept_second))


@functools.lru_cache(maxsize=4096)
def _chance_jaccard_of_sizes(a, b, kept_a, kept_b, shared):
    from scipy.stats import hypergeom
    available = np.arange(min(a, shared) + 1)  # members of the first set that the second fit also kept
    both = np.arange(min(a, b) + 1)
    p_available = hypergeom.pmf(available, kept_a, shared, a)
    p_both = hypergeom.pmf(both[:, None], kept_b, available[None, :], b)
    return float((both / (a + b - both)) @ p_both @ p_available)


def significant_overlap(regression):
    """Jaccard similarity of the sets of significant predictors, between tasks and between sizes.

    Two tasks are compared at the same size and averaged over the sizes; two sizes are compared on the
    same task and averaged over the tasks. A pair of fits with no significant predictor at all has no
    Jaccard similarity and is left out. Signs are ignored. Returns {"task" | "model": {"labels",
    "matrix", "sd", "chance", "shared" (mean number in common), "n" (pairs averaged)}}, symmetric with
    NaN on the diagonal."""
    fitted = {key: (_significant(cell), {name for name, t in cell["t"].items() if np.isfinite(t)})
              for key, cell in regression["cells"].items()}
    fitted = {key: value for key, value in fitted.items() if value[1]}
    out = {}
    for axis, labels, others in (("task", regression["tasks"], regression["models"]),
                                 ("model", regression["models"], regression["tasks"])):
        result = {name: np.full((len(labels), len(labels)), np.nan) for name in ("matrix", "sd", "chance", "shared")}
        result["n"] = np.zeros((len(labels), len(labels)), dtype=int)
        for i, j in itertools.combinations(range(len(labels)), 2):
            rows = []
            for other in others:
                keys = [(label, other) if axis == "task" else (other, label) for label in (labels[i], labels[j])]
                if not all(key in fitted for key in keys):
                    continue
                (a, kept_a), (b, kept_b) = (fitted[key] for key in keys)
                if a | b:
                    rows.append((len(a & b) / len(a | b), _chance_jaccard(a, b, kept_a, kept_b), len(a & b)))
            if not rows:
                continue
            values, chance, shared = np.array(rows, dtype=float).T
            for x, y in ((i, j), (j, i)):
                result["matrix"][x, y], result["chance"][x, y] = values.mean(), chance.mean()
                result["shared"][x, y], result["n"][x, y] = shared.mean(), len(rows)
                result["sd"][x, y] = values.std(ddof=1) if len(rows) > 1 else np.nan
        out[axis] = {"labels": list(labels), **result}
    return out


MAX_SHARED_SIZE = 6  # largest set of coefficients searched for by shared_sets
SHARED_TIES = 5  # equally frequent sets kept per size
SHARED_DRAWS = 100  # random redraws behind its chance level


def _best_sets(baskets, size, floor=2):
    """(support, [every set of `size` items contained in that many baskets]) for the highest support, or
    (0, []) when no set is in at least `floor` baskets. Exact: branches that cannot reach the best
    support found so far are cut."""
    masks = {}
    for index, basket in enumerate(baskets):
        for item in basket:
            masks[item] = masks.get(item, 0) | 1 << index
    items = sorted(masks, key=lambda item: (-masks[item].bit_count(), predictor_key(item)))
    best, found = floor, []

    def extend(chosen, common, candidates):
        nonlocal best, found
        if len(chosen) == size:
            support = common.bit_count()
            if support > best:
                best, found = support, []
            found.append(tuple(chosen))
            return
        options = [(item, common & masks[item]) for item in candidates]
        options = [(item, mask) for item, mask in options if mask.bit_count() >= best]
        # Most frequent first, so that a high support is found early and cuts the rest.
        options.sort(key=lambda option: -option[1].bit_count())
        for i, (item, mask) in enumerate(options[:len(options) - (size - len(chosen)) + 1]):
            if mask.bit_count() >= best:
                extend([*chosen, item], mask, [other for other, _ in options[i + 1:]])

    extend([], (1 << len(baskets)) - 1, items)
    return (best, found) if found else (0, [])


def shared_sets(regression, max_size=MAX_SHARED_SIZE, draws=SHARED_DRAWS):
    """Frequent-itemset ("market basket") view of the fits: for each set size, the predictors that are
    significant together in the most settings.

    Returns {"n": fits, "rows": [{"size", "support", "n_sets" (tied at that support), "sets": [the first SHARED_TIES: {"predictors", "settings": [(task, model)],
    "signs": {predictor: (positive, negative) within those settings}}], "chance", "p"}]}, up to
    `max_size` or until no set is shared by two settings. "chance" is the mean of the highest support
    when each fit's significant predictors are redrawn at random from those it kept (same number), and
    "p" the share of redraws that reach the observed support, counting the observed one."""
    kept, baskets = {}, {}
    for key, cell in regression["cells"].items():
        names = sorted(name for name, t in cell["t"].items() if np.isfinite(t))
        if names:
            kept[key], baskets[key] = names, _significant(cell)
    generator = np.random.default_rng(0)
    random = [[set(generator.choice(kept[key], len(baskets[key]), replace=False).tolist()) for key in kept]
              for _ in range(draws)]
    rows = []
    for size in range(1, max_size + 1):
        support, found = _best_sets(list(baskets.values()), size)
        if not found:
            break
        null = [_best_sets(draw, size)[0] for draw in random]
        sets = []
        for names in found[:SHARED_TIES]:
            names = order_predictors(names)
            settings = [key for key, basket in baskets.items() if basket.issuperset(names)]
            positive = {name: sum(regression["cells"][key]["coef"][name] > 0 for key in settings) for name in names}
            sets.append({"predictors": names, "settings": sorted(settings, key=lambda k: (task_key(k[0]), model_size_key(k[1]))),
                         "signs": {name: (positive[name], len(settings) - positive[name]) for name in names}})
        rows.append({"size": size, "support": support, "n_sets": len(found), "sets": sets,
                     "chance": float(np.mean(null)) if null else float("nan"),
                     "p": (1 + sum(value >= support for value in null)) / (1 + len(null))})
    return {"n": len(baskets), "rows": rows}


def setting_coefficients(regression, threshold, replacement):
    """The same summary for one threshold/replacement, from a grid_topology_hub regression."""
    fits = []
    for setting, cell in regression["cells"].items():
        names = list(cell["coef"])
        result = {"names": names, "coef": [cell["coef"][n] for n in names], "t": [cell["t"][n] for n in names]}
        if np.isfinite(result["coef"]).any():
            fits.append((setting, threshold, replacement, result))
    return _pool_coefficients(fits)


def significant_hub_signals(repository, export_id, trajectory_id, threshold, score="margin",
                            method="ar1", alpha=1.96):
    """Hub predictors established in this setting's combined regression: the churn and composition
    names whose coefficient is significant (|t| >= alpha, ~95% at the default) in the topology+hub fit.
    Empty when the setting has no fit. RQ3 folds only these into the phase analysis, so a hub signal is
    segmented only where it actually co-moves with capability beyond topology."""
    return _significant_hub(_topology_hub_columns(repository, export_id, trajectory_id, threshold, score),
                            method, alpha)


def _significant_hub(data, method="ar1", alpha=1.96):
    """significant_hub_signals from the regression inputs of the setting (None: no fit)."""
    if data is None:
        return []
    result = ts.standardized_ols(data["y"], data["columns"], method)
    tstat = dict(zip(result["names"], result["t"]))
    return [name for name in result["names"] if is_hub_predictor(name)
            and name in tstat and np.isfinite(tstat[name]) and abs(tstat[name]) >= alpha]


PREWHITEN_METHODS = ("difference", "ar1", "none")


def _replacements(repository, export_id):
    """{replacement label: first trajectory id} of one export."""
    traj = repository.trajectories(export_id)
    if traj.empty:
        return {}
    key = "replacement_condition" if "replacement_condition" in traj else "replacement"
    return traj.drop_duplicates(key).set_index(key).trajectory_id.to_dict()


def _threshold_designs(repository, export_id, trajectory_id):
    """[(threshold, feature rows, topology columns)] of one setting, from a single read.

    Same columns, in the same order, as topology_columns gives at each threshold."""
    tf = repository.select(export_id, "trajectory_features", trajectory_id)
    if tf.empty:
        return []
    # Read the recorded pieces directly: select() would also recompute churn across joined pieces,
    # which takes seconds per setting and is not used here (centrality means/medians are per step).
    mf = pd.concat([repository._select(export_id, "trajectory_metric_features", piece, quantile=.95)
                    for piece in repository.pieces(export_id, trajectory_id)], ignore_index=True)
    wide = {} if mf.empty else {
        stat: mf.pivot_table(index=["threshold", "step"], columns="metric", values=stat, aggfunc="first")
        for stat in CENTRALITY_STATS if stat in mf.columns}
    out = []
    for threshold, rows in tf.sort_values("step").groupby("threshold"):
        columns = {name: rows[name].to_numpy(float) for name in GRAPH_FEATURES if name in rows}
        keys = pd.MultiIndex.from_product([[threshold], rows.step])
        for stat, table in wide.items():
            values = table.reindex(keys).to_numpy(float)
            # A metric with no value at this threshold has no column here, as in topology_columns.
            columns.update({f"{metric} ({stat})": values[:, j] for j, metric in enumerate(table.columns)
                            if not np.isnan(values[:, j]).all()})
        if columns:
            out.append((float(threshold), rows, columns))
    return out


def threshold_fits(repository, replacement, scores=("margin",), methods=("difference",)):
    """RQ1 adjusted R² at every threshold for each grid setting, score and prewhitening mode.

    Same regression as grid_system, reading each setting once. Returns one record per fit; adj_r2
    is NaN where the fit is undefined. Settings without this replacement or score are skipped, never substituted."""
    out = []
    for row in latest_full_exports(repository).itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        for threshold, rows, columns in _threshold_designs(repository, row.export_id, tid):
            live = float(rows.is_live.mean()) if "is_live" in rows else 1.0
            for score in scores:
                if score_column(score) not in rows.columns or not _has_values(rows[score_column(score)]):
                    continue
                y = rows[score_column(score)].to_numpy(float)
                for method in methods:
                    result = ts.standardized_ols(y, columns, method)
                    out.append({"task": row.task, "model": row.model, "replacement": replacement,
                                "threshold": threshold, "score": score, "method": method,
                                "adj_r2": result["adj_r2"], "n": result["n"], "live": live})
    return sorted(out, key=lambda r: (task_key(r["task"]), model_size_key(r["model"]), r["threshold"]))


def _mean_fits(fits, by, n_settings):
    """Mean adjusted R² per configuration (`by`) over the same n_settings (task, model) settings.

    Undefined or missing fits count as 0 (nothing explained). Averaging only the defined ones would
    favour configurations whose networks are empty in all but a few easy settings."""
    frame = pd.DataFrame(fits)
    if frame.empty or not n_settings:
        return pd.DataFrame(columns=[*by, "mean", "fitted"])
    frame = frame.assign(adj_r2=frame.adj_r2.where(np.isfinite(frame.adj_r2)))
    grouped = frame.groupby(by, sort=True).adj_r2
    return pd.DataFrame({"mean": grouped.sum() / n_settings, "fitted": grouped.count()}).reset_index()


def best_threshold(fits):
    """{threshold, mean, fitted, n_settings} with the highest mean adjusted R², or None.

    `fits` are threshold_fits records of one replacement, score and prewhitening mode."""
    n = len({(f["task"], f["model"]) for f in fits})
    table = _mean_fits(fits, ["threshold"], n)
    if table.empty or not table.fitted.any():
        return None
    return {**table.loc[table["mean"].idxmax()].to_dict(), "n_settings": n}


def best_configurations(repository, scores):
    """{prewhitening mode: best (replacement, threshold, score)} over the whole grid.

    Tries every replacement × threshold × score; takes tens of seconds on the full grid."""
    exports = latest_full_exports(repository).export_id
    replacements = sorted({name for eid in exports for name in _replacements(repository, eid)})
    fits = [fit for name in replacements for fit in threshold_fits(repository, name, scores, PREWHITEN_METHODS)]
    n = len({(f["task"], f["model"]) for f in fits})
    table = _mean_fits(fits, ["method", "replacement", "threshold", "score"], n)
    table = table[table.fitted > 0]
    return {method: {**rows.loc[rows["mean"].idxmax()].to_dict(), "n_settings": n, "tried": len(rows)}
            for method, rows in table.groupby("method")}


def supported_configurations(fits, method, min_checkpoints=100):
    """Configurations (replacement, threshold, score) of the combined fit, best mean adjusted R² first,
    limited to the well-supported ones: a defined fit in every (task, model) setting, each on at least
    `min_checkpoints` checkpoints. A fit on few checkpoints has nearly as many predictors as points and
    reaches an R² close to 1 whatever the data, so without this limit such fits decide the ranking.

    `fits` are the records of topology_hub_coefficients. Returns {"rows": [{"replacement", "threshold",
    "score", "mean", "sd" (over settings), "weak" (10th percentile over settings), "shift" (largest change
    of the mean at the next lower or higher threshold, None without a neighbour fitted in every setting),
    "min_n", "median_n", "tasks": {task: mean over sizes}}],
    "tasks", "n_settings", "tried", "partial_scores": scores not recorded in every setting}."""
    out = {"rows": [], "tasks": [], "n_settings": 0, "tried": 0, "partial_scores": []}
    frame = pd.DataFrame(fits)
    if frame.empty:
        return out
    n_settings = len(frame[["task", "model"]].drop_duplicates())
    recorded = frame.drop_duplicates(["score", "task", "model"]).groupby("score").size()
    frame = frame[frame.method == method]
    frame = frame.assign(adj_r2=frame.adj_r2.where(np.isfinite(frame.adj_r2)))
    out.update(tasks=sorted(frame.task.unique(), key=task_key), n_settings=n_settings,
               partial_scores=sorted(recorded.index[recorded < n_settings]))
    grid = sorted(frame.threshold.unique())
    complete = {key: values.mean() for key, values in frame.groupby(["replacement", "score", "threshold"]).adj_r2
                if values.count() == n_settings}
    for (replacement, threshold, score), group in frame.groupby(["replacement", "threshold", "score"]):
        out["tried"] += 1
        at = grid.index(threshold)
        near = [complete[replacement, score, t] for t in grid[max(at - 1, 0):at] + grid[at + 1:at + 2]
                if (replacement, score, t) in complete]
        if group.adj_r2.count() < n_settings or group.n.min() < min_checkpoints:
            continue
        out["rows"].append({"replacement": replacement, "threshold": float(threshold), "score": score,
                            "mean": float(group.adj_r2.mean()), "sd": float(group.adj_r2.std(ddof=1)),
                            "weak": float(group.adj_r2.quantile(.1)),
                            "shift": float(max(abs(v - group.adj_r2.mean()) for v in near)) if near else None,
                            "min_n": int(group.n.min()), "median_n": float(group.n.median()),
                            "tasks": group.groupby("task").adj_r2.mean().to_dict()})
    out["rows"].sort(key=lambda row: (-row["mean"], -row["min_n"]))
    return out


RADAR_FLOOR = .2  # radius of the worst configuration on each axis


def radar_profiles(best):
    """The metrics of supported_configurations as radar axes; outward is better on all of them.

    Each axis runs from the worst listed configuration (radius RADAR_FLOOR, so that one worst value does
    not collapse the outline) to the best (radius 1). On an axis where all are equal, all sit at 1; a missing
    value sits at RADAR_FLOOR. `area` is the share of the full polygon that an outline covers; it depends on
    the order of the axes, which is fixed. Returns {"axes": [{"name", "worst", "best", "digits"}], "rows":
    [{**row, "values", "radii", "area"}] with the largest area first}."""
    rows, tasks = best["rows"], best["tasks"]
    if not rows:
        return {"axes": [], "rows": []}
    # name, digits, sign (-1: lower is better, so the axis is reversed), values
    metrics = [*[(f"R² {task.replace('_', ' ')}", 2, 1, [r["tasks"][task] for r in rows]) for task in tasks],
               ("weak-fit R²", 2, 1, [r["weak"] for r in rows]),
               ("threshold stability (ΔR²)", 3, -1, [r["shift"] for r in rows]),
               ("fewest checkpoints", 0, 1, [r["min_n"] for r in rows])]
    axes, radii, columns = [], [], []
    for name, digits, sign, values in metrics:
        values = np.array([np.nan if v is None else v for v in values], dtype=float)
        if np.isnan(values).all():
            continue
        signed = sign * values
        low, high = np.nanmin(signed), np.nanmax(signed)
        radius = RADAR_FLOOR + (1 - RADAR_FLOOR) * (signed - low) / (high - low) if high > low else signed * 0 + 1
        radii.append(np.where(np.isnan(radius), RADAR_FLOOR, radius))
        columns.append(values)
        axes.append({"name": name, "worst": float(sign * low), "best": float(sign * high), "digits": digits})
    radii, columns = np.column_stack(radii), np.column_stack(columns)
    areas = (radii * np.roll(radii, -1, axis=1)).mean(axis=1)
    out = [{**row, "values": columns[i].tolist(), "radii": radii[i].tolist(), "area": float(areas[i])}
           for i, row in enumerate(rows)]
    return {"axes": axes, "rows": sorted(out, key=lambda row: -row["area"])}


def _model_params(model):
    """Parameter count in millions parsed from a Pythia-style id (pythia-1.4b -> 1400), else NaN."""
    known, value, _ = model_size_key(model)
    return value if known == 0 else float("nan")


def _rank_corr(a, b):
    """Pearson correlation of two (already rank-transformed) vectors with its two-sided p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = a.size
    if n < 4 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan"), int(n)
    r = float(np.clip(np.corrcoef(a, b)[0, 1], -1, 1))
    from scipy import stats  # transitive dashboard dependency (via hmmlearn)
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), n - 2)), int(n)


def _residual(a, b):
    a, b = a - a.mean(), b - b.mean()
    return a - b * (a @ b) / (b @ b) if (b @ b) else a


def fit_quality(regression):
    """Does topology explain behavior better in bigger / more competent models?

    One point per (task, model) setting of the RQ1 grid: adjusted R² of the topology regression,
    model size (parameters) and the final oriented behavioral score. Score units differ by task
    (logit differences vs probabilities), so performance is min-max scaled within each task
    (`perf`: 0 = weakest size on that task, 1 = strongest) and the association statistics use
    within-task ranks: each variable is ranked inside its task, then ranks are pooled across tasks
    (a stratified Spearman correlation). Size and competence are strongly collinear in the Pythia
    suite, so partial rank correlations (each controlling for the other) are reported too.
    """
    rows = [{"task": task, "model": model, "params_m": _model_params(model),
             "adj_r2": cell.get("adj_r2", float("nan")), "final": cell.get("final_score", float("nan"))}
            for (task, model), cell in regression.get("cells", {}).items()]
    frame = pd.DataFrame(rows, columns=["task", "model", "params_m", "adj_r2", "final"])
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["adj_r2", "params_m", "final"])
    if frame.empty:
        return {"points": [], "per_task": {}, "pooled": {}, "partial": {}, "n": 0}
    group = frame.groupby("task")
    low, high = group.final.transform("min"), group.final.transform("max")
    frame["perf"] = ((frame.final - low) / (high - low).replace(0, np.nan))
    for column in ("params_m", "final", "adj_r2"):
        frame[f"{column}_rank"] = group[column].rank(pct=True)
    frame["_order"] = frame.task.map(lambda task: task_key(task)[0])
    frame = frame.sort_values(["_order", "task", "params_m"]).drop(columns="_order")

    def stat(data, x, y):
        r, p, n = _rank_corr(data[f"{x}_rank"], data[f"{y}_rank"])
        return {"rho": r, "p": p, "n": n}

    pooled = {"size_r2": stat(frame, "params_m", "adj_r2"), "perf_r2": stat(frame, "final", "adj_r2"),
              "size_perf": stat(frame, "params_m", "final")}
    r2, size, perf = (frame[f"{c}_rank"].to_numpy(float) for c in ("adj_r2", "params_m", "final"))
    partial = {}
    if len(frame) >= 5:
        rho, p, n = _rank_corr(_residual(r2, size), _residual(perf, size))
        partial["perf_r2_given_size"] = {"rho": rho, "p": p, "n": n}
        rho, p, n = _rank_corr(_residual(r2, perf), _residual(size, perf))
        partial["size_r2_given_perf"] = {"rho": rho, "p": p, "n": n}
    per_task = {}
    for task, data in frame.groupby("task", sort=False):
        per_task[task] = {"size_r2": stat(data, "params_m", "adj_r2"),
                          "perf_r2": stat(data, "final", "adj_r2"), "n": len(data)}
    points = frame[["task", "model", "params_m", "adj_r2", "final", "perf"]].to_dict("records")
    return {"points": points, "per_task": per_task, "pooled": pooled, "partial": partial,
            "n": int(len(frame))}


def topology_system(repository, export_id, trajectory_id, threshold, method="difference", max_lag=5):
    """RQ1: one multivariate model (y = behavioral score, X = topology) + per-metric lead-lag."""
    tf = _features(repository, export_id, trajectory_id, threshold)
    if tf.empty:
        return None
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id, threshold=threshold, quantile=.95)
    steps, columns = topology_columns(tf, mf)
    y = tf.set_index("step").oriented_clean_score.reindex(steps).to_numpy(float)
    cc = {name: ts.cross_correlation(series, y, max_lag, method) for name, series in columns.items()}
    return {"result": ts.standardized_ols(y, columns, method), "steps": steps, "cc": cc,
            "band": next(iter(cc.values()))["band"] if cc else float("nan"),
            "live": float(tf.is_live.mean()) if "is_live" in tf else 1.0}


def _metric_columns(repository, export_id, trajectory_id, threshold):
    """{steps, columns} of every metric of one setting (the predictors of the combined regression:
    topology, hub turnover, hub composition), or None when unavailable.

    All checkpoints are kept: a hub metric is NaN where it is undefined, and each correlation then uses
    the checkpoints where both of its series are defined."""
    data = _setting_columns(repository, export_id, trajectory_id, threshold)
    if data is None:
        return None
    hub = _hub_series(repository, export_id, trajectory_id, threshold)
    return {"steps": data["steps"],
            "columns": {**data["columns"],
                        **{name: series.reindex(data["steps"]).to_numpy(float) for name, series in hub.items()}}}


def metric_settings(repository, threshold, replacement):
    """[{task, model, steps, columns}] with every metric of every setting of the grid."""
    out = []
    for row, _, data in _each_setting(repository, replacement,
                                      lambda export_id, tid: _metric_columns(repository, export_id, tid, threshold)):
        if data is not None:
            out.append({"task": row.task, "model": row.model, **data})
    return out


MIN_SHARED = 4  # checkpoints two series must share for their correlation to be reported


def _paired_correlation(x, y, method):
    """Lag-0 _cross_correlation on the positions where both series are defined (NaN when too few).

    ts.cross_correlation drops the gaps of each series separately, which would misalign two series
    with different gaps, so the shared positions are selected first."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    both = np.isfinite(x) & np.isfinite(y)
    if both.sum() < MIN_SHARED:
        return {"lag0": float("nan"), "band": float("nan")}
    return _cross_correlation(x[both], y[both], 0, method)


def _step_series(data):
    """{metric: {step: value}} for intersect-by-step cross-correlation across settings."""
    return {name: dict(zip(data["steps"], series)) for name, series in data["columns"].items()}


def cross_setting(repository, export_id, trajectory_id, threshold, axis="task", method="difference"):
    """RQ1: cross-correlate every metric (topology and hub) between this setting and its siblings.

    The selected setting keeps its own column (`selected` names it; r = 1 wherever the metric varies),
    in the same task/size order as the others, so the plot always shows the full set of settings.
    axis='task' holds the model fixed and varies task; axis='model' holds the task fixed. Siblings
    are deduplicated to the most recent export per model/task (so a regenerated model is not listed
    twice), and the rows span all predictors of the combined regression.
    """
    _, model, task = repository.identify(export_id)
    frame = latest_full_exports(repository)
    current = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
    replacement = current.get("replacement_condition") or current.get("replacement")
    base = _metric_columns(repository, export_id, trajectory_id, threshold)
    if base is None:
        return None
    base_series = _step_series(base)
    if axis == "task":
        others = frame[(frame.model == model) & (frame.task != task)]
        column, own, sort_key = "task", str(task), task_key
    else:
        others = frame[(frame.task == task) & (frame.model != model)]
        column, own, sort_key = "model", str(model), model_size_key
    columns, names = {own: base_series}, list(base_series)
    for other in others.itertuples():
        tid = _representative_trajectory(repository, other.export_id, replacement)
        if tid is None:
            continue
        data = _metric_columns(repository, other.export_id, tid, threshold)
        if data is None:
            continue
        label = str(getattr(other, column))
        columns[label] = _step_series(data)
        names.extend(columns[label])
    cols = sorted(columns, key=sort_key)
    rows, matrix, band = order_predictors(names), [], 0.2
    for feature in rows:
        row = []
        for label in cols:
            other = columns[label]
            if feature not in base_series or feature not in other:
                row.append(float("nan"))
                continue
            steps = sorted(set(base_series[feature]) & set(other[feature]))
            out = _paired_correlation([base_series[feature][s] for s in steps],
                                      [other[feature][s] for s in steps], method)
            if np.isfinite(out["band"]):
                band = out["band"]
            row.append(out["lag0"])
        matrix.append(row)
    return {"matrix": matrix, "rows": rows, "cols": cols, "band": band, "selected": own}


def _nan_summary(values, bands):
    """Mean, SD, range, count, share beyond the noise band, and a pooled band of the defined correlations.

    `share` is the fraction of settings beyond their own band (a majority vote). `band` is the noise
    band for the *mean*: each setting's band ≈ 1.96/√n_eff, so the mean of k of them has band
    rms(bands)/√k — a proper test of whether the averaged effect is non-zero, far more sensitive than
    requiring a majority of the individually noisier settings to each clear their own band."""
    values, bands = np.asarray(values, float), np.asarray(bands, float)
    ok = np.isfinite(values)
    if not ok.any():
        nan = float("nan")
        return {"mean": nan, "sd": nan, "low": nan, "high": nan, "share": nan, "n": 0, "band": nan}
    values, bands = values[ok], bands[ok]
    finite = np.isfinite(bands)
    pooled = float(np.sqrt((bands[finite] ** 2).mean() / finite.sum())) if finite.any() else float("nan")
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            "low": float(values.min()), "high": float(values.max()),
            "share": float((np.abs(values) > bands).mean()), "n": int(values.size), "band": pooled}


def lag_overview(crosscorr):
    """RQ1 lead-lag profiles averaged over model sizes: one metric x lag panel per task, plus all tasks.

    Returns {"lags", "metrics", "panels": [(title, {metric: [summary per lag]})]}. Every setting has
    equal weight. Duplicate metrics and metrics undefined in every setting are left out."""
    lags, per_task = crosscorr["lags"], crosscorr["per_task"]
    groups = [(task, per_task[task]) for task in crosscorr["tasks"]]
    groups.append(("all tasks", [entry for _, entries in groups for entry in entries]))
    defined = {e["metric"] for e in groups[-1][1] if np.isfinite(e["values"]).any()}
    metrics = distinct_metrics(defined)
    panels = []
    for title, entries in groups:
        panel = {}
        for metric in metrics:
            rows = [e for e in entries if e["metric"] == metric]
            panel[metric] = [_nan_summary([e["values"][i] for e in rows], [e["band"] for e in rows])
                             for i in range(len(lags))]
        panels.append((title, panel))
    return {"lags": lags, "metrics": metrics, "panels": panels}


def cross_setting_all(repository, threshold, replacement, axis="task", method="difference", settings=None):
    """RQ1: how similarly each metric (topology and hub) evolves across settings, over the whole grid.

    axis='task' correlates every pair of tasks within a model size (one column per size);
    axis='model' correlates every pair of sizes within a task (one column per task). Each cell
    summarises the lag-0 correlations of its pairs, on the checkpoints the two settings share; the
    last column, 'all', pools every pair. No setting is singled out as the reference. `settings` is
    metric_settings(...) when already loaded."""
    if settings is None:
        settings = metric_settings(repository, threshold, replacement)
    groups = {}
    for data in settings:
        fixed, varied = (data["model"], data["task"]) if axis == "task" else (data["task"], data["model"])
        groups.setdefault(str(fixed), {})[str(varied)] = data
    cols = sorted(groups, key=model_size_key if axis == "task" else task_key)
    rows = distinct_metrics([name for group in groups.values() for data in group.values() for name in data["columns"]])
    pairs = {(name, col): ([], []) for name in rows for col in cols}
    for col in cols:
        for a, b in itertools.combinations(groups[col].values(), 2):
            shared, ia, ib = np.intersect1d(a["steps"], b["steps"], return_indices=True)
            for name in rows:
                if name in a["columns"] and name in b["columns"]:
                    out = _paired_correlation(a["columns"][name][ia], b["columns"][name][ib], method)
                    pairs[name, col][0].append(out["lag0"])
                    pairs[name, col][1].append(out["band"])
    table = {}
    for name in rows:
        for col in cols:
            table[name, col] = _nan_summary(*pairs[name, col])
        table[name, "all"] = _nan_summary(*(sum((pairs[name, col][i] for col in cols), []) for i in (0, 1)))
    rows = [name for name in rows if table[name, "all"]["n"]]
    return {"rows": rows, "cols": cols + ["all"] if cols else [], "cells": table}


def topology_trends(repository, threshold, replacement):
    """RQ1 trend small multiples: each topology metric's trajectory over training for every (task, size).

    Returns {"metrics": ordered metric names present (from LAG_METRICS), "tasks": ordered tasks,
    "series": {(metric, task): [{"model", "steps", "values"}] sorted by size}, "live": mean live}."""
    series, tasks, lives = {}, set(), []
    for row, _, data in _each_setting(repository, replacement,
                                      lambda export_id, tid: _setting_columns(repository, export_id, tid, threshold)):
        if data is None:
            continue
        lives.append(data["live"])
        tasks.add(row.task)
        for metric in LAG_METRICS:
            if metric in data["columns"]:
                series.setdefault((metric, row.task), []).append(
                    {"model": row.model, "steps": data["steps"], "values": data["columns"][metric]})
    for entries in series.values():
        entries.sort(key=lambda entry: model_size_key(entry["model"]))
    tasks = sorted(tasks, key=task_key)
    metrics = [metric for metric in LAG_METRICS if any((metric, task) in series for task in tasks)]
    return {"metrics": metrics, "tasks": tasks, "series": series,
            "live": float(np.mean(lives)) if lives else 1.0}


def _comovement_matrix(columns, method):
    """(names, metric x metric lag-0 correlations) of the distinct metrics of one setting.

    The same numbers as _paired_correlation for each pair, computed at once for all pairs of metrics
    that are defined at the same checkpoints. NaN where a metric is constant or too few are shared."""
    names = distinct_metrics(list(columns))
    out = np.full((len(names), len(names)), np.nan)
    if not names:
        return names, out
    values = np.array([columns[name] for name in names], float)
    gaps = {}  # {defined checkpoints: indices of the metrics defined exactly there}
    for index, row in enumerate(np.isfinite(values)):
        gaps.setdefault(row.tobytes(), (row, []))[1].append(index)
    for (row_a, a), (row_b, b) in itertools.combinations_with_replacement(gaps.values(), 2):
        both = row_a & row_b
        if both.sum() < MIN_SHARED:
            continue
        white = {k: ts._standardize(ts.prewhiten(values[k][both], method)) for k in {*a, *b}}
        kept_a, kept_b = ([k for k in group if white[k].any()] for group in (a, b))
        if not kept_a or not kept_b:
            continue
        left, right = (np.array([white[k] for k in kept]) for kept in (kept_a, kept_b))
        block = left @ right.T / left.shape[1]
        out[np.ix_(kept_a, kept_b)] = block
        out[np.ix_(kept_b, kept_a)] = block.T
    return names, out


def metric_comovement(repository, threshold, replacement, method="ar1", scope="selected",
                      export_id=None, trajectory_id=None, settings=None):
    """Co-movement: lower-triangular metric x metric correlation of the trajectories of every metric
    (topology, hub turnover, hub composition).

    scope='selected' uses the one selected setting; scope='all' averages the pairwise correlation over
    every grid setting (`settings`: metric_settings(...) when already loaded). Returns {"metrics":
    ordered names, "matrix": lower-triangular (upper = NaN)}, and for 'all' also "sd" and "n", the SD
    over settings and the number of settings with a defined correlation, in the same layout."""
    if scope == "all":
        if settings is None:
            settings = metric_settings(repository, threshold, replacement)
    else:
        data = None if export_id is None else _metric_columns(repository, export_id, trajectory_id, threshold)
        settings = [] if data is None else [data]
    found = [_comovement_matrix(data["columns"], method) for data in settings]
    names = distinct_metrics([name for own, _ in found for name in own])
    if not names:
        return {"metrics": [], "matrix": []}
    index = {name: position for position, name in enumerate(names)}
    stack = np.full((len(found), len(names), len(names)), np.nan)
    for layer, (own, matrix) in zip(stack, found):
        keep = [k for k, name in enumerate(own) if name in index]
        where = [index[own[k]] for k in keep]
        layer[np.ix_(where, where)] = matrix[np.ix_(keep, keep)]
    defined = np.isfinite(stack)
    # A metric that never varies in any setting has no correlation at all: leave its row out.
    kept = np.flatnonzero((defined.any(axis=0) & ~np.eye(len(names), dtype=bool)).any(axis=0))
    names, stack, defined = [names[k] for k in kept], stack[:, kept][:, :, kept], defined[:, kept][:, :, kept]
    n = defined.sum(axis=0)
    total = np.where(defined, stack, 0).sum(axis=0)
    mean = np.divide(total, n, out=np.full(n.shape, np.nan), where=n > 0)
    squares = np.where(defined, (np.where(defined, stack, 0) - mean) ** 2, 0).sum(axis=0)
    sd = np.sqrt(np.divide(squares, n - 1, out=np.full(n.shape, np.nan), where=n > 1))
    upper = np.triu_indices(len(names))
    mean[upper] = sd[upper] = np.nan
    result = {"metrics": names, "matrix": mean.tolist()}
    if scope == "all":
        result.update(sd=sd.tolist(), n=n.tolist())
    return result


def hub_turnover(repository, export_id, trajectory_id, threshold, metric, quantile=.95, method="difference", score="margin"):
    """RQ2: churn vs behavioral score, with their prewhitened cross-correlation."""
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id,
                           threshold=threshold, metric=metric, quantile=quantile)
    if mf.empty:
        return pd.DataFrame(), None
    rows = mf.sort_values("step")[["step", "churn", "size"]]
    tf = _features(repository, export_id, trajectory_id, threshold, score)
    if not tf.empty:
        rows = rows.merge(tf[["step", "oriented_clean_score"]].drop_duplicates("step"), on="step", how="left")
    cc = None
    if "oriented_clean_score" in rows:
        # Churn is undefined at the first checkpoint and wherever consecutive hub sets are empty.
        both = rows.dropna(subset=["churn", "oriented_clean_score"])
        if len(both) > 5:
            cc = _cross_correlation(both.churn.to_numpy(float), both.oriented_clean_score.to_numpy(float), 5, method)
            cc = cc if np.isfinite(cc["lag0"]) else None
    return rows, cc


def scree(repository, export_id, trajectory_id, threshold, metric, step):
    """RQ2: sorted centrality values at one checkpoint + the auto-elbow index."""
    comp = repository.select(export_id, "components", trajectory_id,
                             threshold=threshold, metric=metric, step=step, columns=["value"])
    values = comp.value.tolist()
    return values, elbow_index(values)


def composition(repository, export_id, trajectory_id, threshold, metric, quantile=.95):
    """RQ2: hub component-type fractions over training."""
    return repository.select(export_id, "hub_composition", trajectory_id,
                             threshold=threshold, metric=metric, quantile=quantile)


def _members_by_step(repository, export_id, trajectory_id, threshold, metric, quantile=.95):
    roles = repository.select(export_id, "roles", trajectory_id, threshold=threshold, metric=metric, quantile=quantile)
    return {int(r.step): set(r.members) for r in roles.itertuples()} if not roles.empty else {}


def hub_overlap(repository, export_id, trajectory_id, threshold, metric):
    """RQ2: per-step hub-set Jaccard between this task and each sibling task (same model)."""
    _, model, task = repository.identify(export_id)
    frame = repository.exports_frame()
    current = _members_by_step(repository, export_id, trajectory_id, threshold, metric)
    meta = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
    replacement = meta.get("replacement_condition") or meta.get("replacement")
    graph_version, resolution = meta.get("graph_version"), meta.get("resolution")
    series = {}
    for _, other in frame[(frame.model == model) & (frame.task != task)].iterrows():
        tid = _match_trajectory(repository, other.export_id, replacement, graph_version, resolution)
        if tid is None:
            continue
        theirs = _members_by_step(repository, other.export_id, tid, threshold, metric)
        rows = [{"step": step, "jaccard": jaccard(current[step], theirs[step])}
                for step in sorted(set(current) & set(theirs)) if jaccard(current[step], theirs[step]) is not None]
        if rows:
            series[f"{task} ∩ {other.task}"] = pd.DataFrame(rows)
    return series


# Column of the RQ2 turnover table that averages churn over every centrality's hub set.
OVERALL_TURNOVER = "mean over centralities"


def _series_grid(repository, threshold, replacement, load, method="difference", max_lag=5, score="margin",
                 mean_name=None):
    """Shared engine of the RQ2 grids: every (task, size) setting supplies a set of named series
    (`load(export_id, trajectory_id)` -> {name: pd.Series indexed by step}, or None), and each one
    is related to the behavioral score in two ways:

    - per series, the prewhitened cross-correlation with the score (lag-0 cell + full lag curve),
      with a `status` saying when it is undefined: 'constant' (the series never varies, so it
      standardizes to zeros and would read as an exact 0) or 'constant score';
    - jointly, one standardized OLS of the prewhitened score on all of the setting's series (the
      RQ1 machinery: constant/aliased columns dropped, t-statistics, adjusted R²), which the
      dashboard writes out as one equation per setting.

    Each series' correlation uses its own aligned checkpoints (as before); the regression uses the
    checkpoints every series shares.

    `mean_name` adds a cell (listed first in `metrics`) correlating the per-checkpoint mean of all
    series with the score. It stays out of the regression, where it is collinear with its parts."""
    cells, seen, per_task, lags = {}, [], {}, None
    fits, names = {}, []

    def read(export_id, tid):
        tf = _features(repository, export_id, tid, threshold, score)
        behavioral = None if tf.empty else tf.set_index("step").oriented_clean_score.dropna()
        return behavioral, None if behavioral is None or behavioral.empty else load(export_id, tid)

    for row, _, (behavioral, series) in _each_setting(repository, replacement, read):
        if not series:
            continue
        aligned = {}
        if mean_name:
            series = {**series, mean_name: pd.DataFrame(series).mean(axis=1, skipna=False)}
        for name, values in series.items():
            values = values.dropna()  # undefined checkpoints are left out, not read as 0
            steps = [s for s in values.index.tolist() if s in behavioral.index]
            if len(steps) < 5:
                continue
            x = values.reindex(steps).to_numpy(float)
            y = behavioral.reindex(steps).to_numpy(float)
            cc = _cross_correlation(x, y, max_lag, method)
            lags = cc["lags"]
            status = ("constant score" if ts.is_constant(y, method)
                      else "constant" if ts.is_constant(x, method) else "ok")
            cells[(row.task, row.model, name)] = {"lag0": cc["lag0"], "band": cc["band"], "status": status,
                                                  "peak_lag": cc["peak_lag"], "peak_value": cc["peak_value"]}
            if name == mean_name:
                continue
            per_task.setdefault(row.task, []).append(
                {"model": row.model, "metric": name, "values": cc["values"], "band": cc["band"]})
            aligned[name] = values
            if name not in seen:
                seen.append(name)
        common = sorted(set(behavioral.index).intersection(*(set(v.index) for v in aligned.values()))) if aligned else []
        if len(common) < max(5, len(aligned) + 3):  # too few points to leave residual freedom
            continue
        columns = {name: values.reindex(common).to_numpy(float)
                   for name, values in sorted(aligned.items())}
        result = ts.standardized_ols(behavioral.reindex(common).to_numpy(float), columns, method)
        fits[(row.task, row.model)] = {
            "coef": dict(zip(result["names"], (float(c) for c in result["coef"]))),
            "t": dict(zip(result["names"], (float(t) for t in result["t"]))),
            "status": dict(zip(result["names"], result.get("status", []))),
            "adj_r2": result["adj_r2"], "n": result["n"], "rank": result.get("rank")}
        names.extend(result["names"])
    tasks = sorted(per_task, key=task_key)
    for task in tasks:
        per_task[task] = sorted(per_task[task], key=lambda e: (model_size_key(e["model"]), e["metric"]))
    regression = {"cells": fits, "models": sorted({m for _, m in fits}, key=model_size_key),
                  "tasks": sorted({t for t, _ in fits}, key=task_key),
                  "predictors": sorted(set(names)), "n_settings": len(fits)}
    has_mean = any(name == mean_name for _, _, name in cells)
    return {"cells": cells, "metrics": ([mean_name] if has_mean else []) + sorted(seen),
            "models": sorted({m for _, m, _ in cells}, key=model_size_key),
            "tasks": sorted({t for t, _, _ in cells}, key=task_key),
            "crosscorr": {"tasks": tasks, "lags": lags or [], "per_task": per_task},
            "regression": regression}


def grid_turnover(repository, threshold, replacement, quantile=.95, method="difference", max_lag=5, score="margin"):
    """RQ2 across the grid: churn ↔ behavioral-score cross-correlation for every (task, size, metric).

    Mirrors the RQ1 lead-lag analysis so the actual result (the correlation and its lead-lag profile)
    is explicit: a lag-0 summary per setting plus the full lag curve per model×metric, grouped by task.
    The table also gets the overall turnover (churn averaged over the centralities' hub sets).
    `regression` holds, per (task, size), the joint fit of Δscore on the churn of every centrality.
    """
    def load(export_id, tid):
        mf = repository.select(export_id, "trajectory_metric_features", tid,
                               threshold=threshold, quantile=quantile)
        if mf.empty:
            return None
        return {metric: group.sort_values("step").set_index("step").churn
                for metric, group in mf.groupby("metric")}

    return _series_grid(repository, threshold, replacement, load, method, max_lag, score,
                        mean_name=OVERALL_TURNOVER)


def grid_churn_level(repository, threshold, replacement, quantile=.95, score="margin"):
    """RQ2 headline: how much hub membership is reassigned over training, per (task, size).

    The direct read on "do the same components keep upper-tail positions, or is prominence
    reassigned?": for each setting the per-checkpoint churn (1 − Jaccard to the previous hub set) is
    averaged over the centralities' hub sets, then summarised as the mean over the first third and the
    last third of recorded checkpoints (does reassignment settle?), each with its SD over checkpoints, and the median overall. Reads only
    the compact metric-feature table through the bounded Repository.select, one setting at a time."""
    frame = latest_full_exports(repository)
    cells = {}
    for row in frame.itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        mf = repository.select(row.export_id, "trajectory_metric_features", tid,
                               threshold=threshold, quantile=quantile)
        if mf.empty or "churn" not in mf:
            continue
        # Overall churn per step = mean over the centralities (each has its own upper-tail hub set).
        series = mf.dropna(subset=["churn"]).groupby("step").churn.mean().sort_index()
        if series.empty:
            continue
        values = series.to_numpy(float)
        third = max(1, len(values) // 3)
        cells[(row.task, row.model)] = {
            "early": float(values[:third].mean()), "late": float(values[-third:].mean()),
            "early_sd": float(values[:third].std(ddof=1)) if third > 1 else float("nan"),
            "late_sd": float(values[-third:].std(ddof=1)) if third > 1 else float("nan"),
            "median": float(np.median(values)), "n": int(values.size)}
    return {"cells": cells, "tasks": sorted({t for t, _ in cells}, key=task_key),
            "models": sorted({m for _, m in cells}, key=model_size_key)}


def grid_composition_dynamics(repository, threshold, replacement, metric, quantile=.95,
                              method="difference", max_lag=5, score="margin"):
    """RQ2: prewhitened cross-correlation of each hub component-TYPE fraction against the behavioral
    score, for every (task, size) — the time-series analysis of the composition panel.

    Answers "when the hubs shift toward a component type (attn q/k/v/z, mlp, embed, logit), does that
    lead or lag performance change?". Same return shape as grid_turnover, so the same table, equations
    and per-task lead-lag heatmaps render it. The fractions are compositional (they sum to 1 per step),
    so a type's rise is another's fall — read the signs as relative shifts, not independent. In the
    joint regression this makes one type's share aliased with the rest (it is reported as such)."""
    def load(export_id, tid):
        comp = repository.select(export_id, "hub_composition", tid,
                                 threshold=threshold, metric=metric, quantile=quantile)
        if comp.empty:
            return None
        pivot = comp.pivot_table(index="step", columns="type", values="fraction", aggfunc="first").fillna(0)
        return {ctype: pivot[ctype] for ctype in pivot.columns}

    return _series_grid(repository, threshold, replacement, load, method, max_lag, score)


def grid_composition(repository, threshold, replacement, metric, quantile=.95, order="task"):
    """RQ2: hub component-type composition for every (task, size), ordered for a stacked grid.

    `order='task'` groups plots by task (then size); `order='model'` groups by size (then task) —
    the user picks which varies slowly down the vertical stack so the training axis stays aligned.
    """
    frame = latest_full_exports(repository)
    items = []
    for row in frame.itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        df = repository.select(row.export_id, "hub_composition", tid,
                               threshold=threshold, metric=metric, quantile=quantile)
        if not df.empty:
            items.append({"task": row.task, "model": row.model, "df": df})
    key = ((lambda it: (task_key(it["task"]), model_size_key(it["model"]))) if order == "task"
           else (lambda it: (model_size_key(it["model"]), task_key(it["task"]))))
    items.sort(key=key)
    return items


def hub_overlap_all(repository, export_id, trajectory_id, threshold, metric, quantile=.95, step=None):
    """RQ2: hub-set Jaccard for EVERY task pair at this model size, over training.

    Returns a pairs×step matrix (for the heatmap), plus — when `step` is given — each task's hub
    member set at that checkpoint and how many tasks share each node (to show which the hubs are).
    """
    _, model, _ = repository.identify(export_id)
    frame = latest_full_exports(repository)
    meta = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
    replacement = meta.get("replacement_condition") or meta.get("replacement")
    members = {}
    for row in frame[frame.model == model].itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        by_step = _members_by_step(repository, row.export_id, tid, threshold, metric, quantile)
        if by_step:
            members[row.task] = by_step
    tasks = sorted(members, key=task_key)
    steps = sorted(set().union(*[set(m) for m in members.values()])) if members else []
    pairs, matrix = [], []
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            pairs.append(f"{a} ∩ {b}")
            matrix.append([jaccard(members[a].get(s, set()), members[b].get(s, set()))
                           if (s in members[a] and s in members[b]) else None for s in steps])
    matrix = [[float("nan") if v is None else v for v in row] for row in matrix]
    members_at, shared = {}, {}
    if step is not None and members:
        for task in tasks:
            members_at[task] = sorted(members[task].get(int(step), set()))
            for node in members_at[task]:
                shared[node] = shared.get(node, 0) + 1
    return {"model": model, "tasks": tasks, "pairs": pairs, "steps": steps, "matrix": matrix,
            "members": members_at, "shared": shared, "step": step}


def grid_churn_trends(repository, threshold, replacement, quantile=ELBOW_QUANTILE):
    """RQ2 churn small multiples: per centrality metric and (task, size), the hub-set churn over training
    (consecutive-checkpoint 1 - Jaccard of the elbow top-k hub set). Same shape as topology_trends:
    {"metrics", "tasks", "series": {(metric, task): [{"model", "steps", "values"}] by size}}."""
    series, tasks = {}, set()
    for row in latest_full_exports(repository).itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        mf = repository.select(row.export_id, "trajectory_metric_features", tid,
                               threshold=threshold, quantile=quantile)
        if mf.empty:
            continue
        tasks.add(row.task)
        for metric, group in mf.groupby("metric"):
            ordered = group.sort_values("step")
            series.setdefault((metric, row.task), []).append(
                {"model": row.model, "steps": ordered.step.tolist(), "values": ordered.churn.to_numpy(float)})
    for entries in series.values():
        entries.sort(key=lambda entry: model_size_key(entry["model"]))
    tasks = sorted(tasks, key=task_key)
    metrics = [metric for metric in CENTRALITY_METRICS if any((metric, task) in series for task in tasks)]
    return {"metrics": metrics, "tasks": tasks, "series": series}


def grid_scree(repository, threshold, replacement, metric, step):
    """RQ2 scree small multiples: sorted centrality values + elbow at one checkpoint, for every (task,
    size). Returns {"tasks", "models", "cells": {(task, model): {"values", "elbow"}}}."""
    cells, tasks, models = {}, set(), set()
    for row in latest_full_exports(repository).itertuples():
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        values, elbow = scree(repository, row.export_id, tid, threshold, metric, step)
        if values:
            cells[(row.task, row.model)] = {"values": values, "elbow": elbow}
            tasks.add(row.task)
            models.add(row.model)
    return {"tasks": sorted(tasks, key=task_key), "models": sorted(models, key=model_size_key), "cells": cells}


def grid_composition_metrics(repository, threshold, replacement, model, quantile=ELBOW_QUANTILE):
    """RQ2 composition small multiples across all centralities, at one model size: for each (metric,
    task), the hub component-type composition over training. Returns {"metrics", "tasks",
    "cells": {(metric, task): df}} with df columns step/type/fraction."""
    cells, tasks = {}, set()
    for row in latest_full_exports(repository).itertuples():
        if row.model != model:
            continue
        tid = _representative_trajectory(repository, row.export_id, replacement)
        if tid is None:
            continue
        df = repository.select(row.export_id, "hub_composition", tid, threshold=threshold, quantile=quantile)
        if df.empty:
            continue
        tasks.add(row.task)
        for metric, group in df.groupby("metric"):
            cells[(metric, row.task)] = group
    return {"metrics": [m for m in CENTRALITY_METRICS if any((m, t) in cells for t in tasks)],
            "tasks": sorted(tasks, key=task_key), "cells": cells}


def grid_overlap_metrics(repository, export_id, trajectory_id, threshold, step, quantile=ELBOW_QUANTILE):
    """RQ2 overlap small multiples across all centralities, at the selected model size: for each metric,
    the task-pair × step hub-set Jaccard (from hub_overlap_all). Returns {"metrics", "per_metric"}."""
    per_metric = {}
    for metric in CENTRALITY_METRICS:
        overlap = hub_overlap_all(repository, export_id, trajectory_id, threshold, metric, quantile, step=step)
        if overlap["pairs"]:
            per_metric[metric] = overlap
    return {"metrics": [m for m in CENTRALITY_METRICS if m in per_metric], "per_metric": per_metric}


def hub_membership(repository, export_id, trajectory_id, threshold, step, quantile=ELBOW_QUANTILE):
    """RQ2 cross-metric hub membership at one checkpoint: which components are in the elbow top-k hub set
    under each centrality. Returns {"components": [ids, by layer], "metrics", "member": {(component,
    metric): bool}}, components ordered by the architecture-reachability order the roles table records."""
    member, components = {}, []
    for metric in CENTRALITY_METRICS:
        by_step = _members_by_step(repository, export_id, trajectory_id, threshold, metric, quantile)
        for component in by_step.get(int(step), set()):
            if component not in components:
                components.append(component)
            member[(component, metric)] = True
    components.sort(key=_component_order)
    return {"components": components, "metrics": list(CENTRALITY_METRICS), "member": member}


def _component_order(component_id):
    """Order components by layer then site so the membership grid reads embed -> blocks -> logit."""
    cid = str(component_id)
    if cid.startswith("hook_embed") or cid in ("embed", "hook_pos_embed"):
        return (-1, 0, cid)
    if cid == "logit":
        return (1_000_000, 0, cid)
    match = re.match(r"blocks\.(\d+)\.", cid)
    return (int(match.group(1)) if match else 999_999, 0, cid)


def phase_signals(repository, export_id, trajectory_id, threshold, metric, score="margin"):
    """Named trajectories used for RQ3 phase detection (behavioral, topology, hub turnover)."""
    tf = _features(repository, export_id, trajectory_id, threshold, score)
    if tf.empty:
        return None, {}
    steps, base = tf.step.tolist(), tf.set_index("step")
    signals = {"behavioral score": base.oriented_clean_score.reindex(steps).to_numpy(float)}
    for name, column in (("edges", "num_edges"), ("density", "density")):
        if column in base:
            signals[name] = base[column].reindex(steps).to_numpy(float)
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id,
                           threshold=threshold, metric=metric, quantile=.95)
    if not mf.empty:
        churn = mf.sort_values("step").set_index("step").churn.reindex(steps).to_numpy(float)
        signals["hub turnover"] = np.nan_to_num(churn)
    return steps, {name: np.nan_to_num(values) for name, values in signals.items()}


def phases(repository, export_id, trajectory_id, threshold, metric, signal, n_states=3, score="margin"):
    """RQ3: change points for every signal (for the aligned strips) + regimes for the chosen one."""
    steps, signals = phase_signals(repository, export_id, trajectory_id, threshold, metric, score)
    if signal not in signals:
        return None
    chosen = signals[signal]
    strip_breaks = {name: ts.change_points(values) for name, values in signals.items()}
    states = ts.hmm_regimes(chosen, n_states=n_states)["states"]
    return {"steps": steps, "values": chosen, "breaks": strip_breaks.get(signal, ts.change_points(chosen)),
            "strip_breaks": strip_breaks, "states": states, "label": signal}


def _signal_order(name):
    """behavioral first, then the predictor ordering used across the other tabs."""
    return (-1, 0, "", 0) if name == "behavioral score" else predictor_key(name)


def _segment_labels(breaks, n):
    """ruptures breakpoints (segment ends) -> per-step segment id 0,1,2,… of length n."""
    boundaries = {b for b in breaks if 0 < b < n}
    labels, segment = [], 0
    for index in range(n):
        labels.append(segment)
        if (index + 1) in boundaries:
            segment += 1
    return labels


def _spread(labels, defined):
    """Labels of the defined steps put back on the full step axis, None elsewhere."""
    labels = iter(labels)
    return [next(labels) if ok else None for ok in defined]


def phase_labels(values, method="pelt_rbf", k=3):
    """Per-step phase/regime label for one signal under one detector (length == len(values)).

    Change-point methods label consecutive segments 0,1,2,…; HMM labels each step with a recurring
    state that can repeat. Labels are None where the signal is undefined, and everywhere when it is
    too short or the detector fails. The unified label form lets the same strip/heatmap render boundaries and recurring regimes alike."""
    values = np.asarray(values, dtype=float)
    defined = np.isfinite(values)
    if not defined.all():
        return _spread(phase_labels(values[defined], method, k), defined)
    n = len(values)
    if n < 4:
        return [None] * n
    try:
        if method == "hmm":
            return ts.regime_path(values, n_states=k)
        if method == "binseg":
            breaks = ts.change_points(values, n_bkps=k)
        elif method == "pelt_l2":
            breaks = ts.change_points(values, model="l2")
        elif method == "pelt_rbf_log":
            breaks = ts.change_points(values, model="rbf", log_transform=True)
        else:
            breaks = ts.change_points(values, model="rbf")
    except Exception:
        return [None] * n
    return _segment_labels(breaks, n)


def joint_phase_labels(matrix, method="pelt_rbf", k=3):
    """Per-step *shared* phase/regime label for a multivariate matrix (n_steps × n_series), one per
    step. Multivariate analogue of phase_labels: change-point methods label consecutive segments that
    are shared across all columns; HMM labels each step with a shared recurring state. None where
    any series is undefined, and everywhere on an empty matrix or detector failure."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    defined = np.isfinite(matrix).all(axis=1)
    if not defined.all():
        return _spread(joint_phase_labels(matrix[defined], method, k), defined)
    n = matrix.shape[0]
    if n < 4 or matrix.shape[1] == 0:
        return [None] * n
    try:
        if method == "hmm":
            return ts.joint_regime_path(matrix, n_states=k)
        if method == "binseg":
            breaks = ts.joint_change_points(matrix, n_bkps=k)
        elif method == "pelt_l2":
            breaks = ts.joint_change_points(matrix, model="l2")
        elif method == "pelt_rbf_log":
            breaks = ts.joint_change_points(matrix, model="rbf", log_transform=True)
        else:
            breaks = ts.joint_change_points(matrix, model="rbf")
    except Exception:
        return [None] * n
    return _segment_labels(breaks, n)


def all_signals(repository, export_id, trajectory_id, threshold, score="margin", method="ar1"):
    """(steps, {name: values}) for every RQ3 signal: behavioral score + the topology coefficients, plus
    the hub predictors (elbow churn and composition) that are significant in this setting's combined
    topology+hub regression (|t| >= 1.96). Hub signals are therefore segmented only where they actually
    co-move with capability beyond topology; undefined checkpoints stay NaN (left unlabeled).

    The behavioral score is absent when the export lacks the selected score type."""
    data = _setting_columns(repository, export_id, trajectory_id, threshold, score)
    if data is None:
        return None, {}
    signals = {"behavioral score": data["y"]} if _has_values(data["y"]) else {}
    signals.update(data["columns"])
    pool = _hub_series(repository, export_id, trajectory_id, threshold)
    design = _join_hub(data["steps"], data["y"], data["columns"], pool) if _has_values(data["y"]) else None
    for name in _significant_hub(design, method):
        if name in pool:
            signals[name] = pool[name].reindex(data["steps"]).to_numpy(float)
    return data["steps"], signals


def hmm_regime_lookup(repository, export_id, trajectory_id, threshold, n_states):
    """Precomputed HMM regime paths for a setting: {signal: {step: state}}, or None if the table
    isn't built yet or holds regimes of an older definition (ts.HMM_VERSION); callers then fit live. HMM is the only expensive detector,
    so it is materialised offline by build_features; the others stay cheap enough to run on render."""
    if not repository.available(export_id, "hmm_regimes"):
        return None
    df = repository.select(export_id, "hmm_regimes", trajectory_id,
                           threshold=threshold, n_states=int(n_states))
    if df.empty or "version" not in df or (df.version != ts.HMM_VERSION).any():
        return None
    return {row.signal: dict(zip(list(row.steps), list(row.states))) for row in df.itertuples()}


def _labels_for(signal, values, steps, method, k, precomputed, score="margin"):
    """Phase labels for one signal: read precomputed HMM regimes when available, else fit/segment.

    The dashboard's "behavioral score" signal carries the selected score type; build_features stores
    its regimes under that type's own signal name ("behavioral score" is the margin)."""
    key = score_signal(score) if signal == "behavioral score" else signal
    if precomputed is not None and key in precomputed:
        return [precomputed[key].get(int(s)) for s in steps]
    return phase_labels(values, method, k)


def phase_detail(repository, export_id, trajectory_id, threshold, signal, method="pelt_rbf", k=3, score="margin"):
    """RQ3 first plot: the chosen signal for the selected setting with its per-step phase labels."""
    steps, signals = all_signals(repository, export_id, trajectory_id, threshold, score)
    if signal not in signals:
        return None
    precomputed = hmm_regime_lookup(repository, export_id, trajectory_id, threshold, k) if method == "hmm" else None
    chosen = np.asarray(signals[signal], dtype=float)
    labels = _labels_for(signal, signals[signal], steps, method, k, precomputed, score)
    return {"steps": steps, "values": chosen, "labels": labels, "label": signal}


def _signal_group(name):
    """Family of an RQ3 signal, for grouping the trend-matrix rows."""
    if name == "behavioral score":
        return "Behavior"
    if name in GRAPH_FEATURES:
        return "Graph topology"
    if name.startswith(f"{HUB_CHURN_PREFIX}: "):
        return "Hub dynamics"
    return "Centrality"


def _segment_direction(zvals):
    """Direction of a z-scored signal within a segment: last-third minus first-third mean. Returns
    (direction, delta) with direction up/down/flat, or (None, nan) when the segment is too short."""
    if zvals.size < 2:
        return None, float("nan")
    third = max(1, zvals.size // 3)
    delta = float(zvals[-third:].mean() - zvals[:third].mean())
    return ("up" if delta > .3 else "down" if delta < -.3 else "flat"), delta


def universal_phases(repository, export_id, trajectory_id, threshold, method="pelt_rbf", k=3, score="margin"):
    """RQ3 universal cut: ONE consensus segmentation across all of a setting's signals.

    Stacks every available RQ3 signal (z-scored over its own defined checkpoints) and fits the
    multivariate detector (joint_phase_labels), so the run splits into a few phases that best explain
    every signal at once. For each phase and signal it reports the trend (rising/falling/flat, from the
    z-scored last-third minus first-third), and for each universal boundary how many signals
    independently place a change-point within one checkpoint of it (consensus strength; change-point
    methods only, where a boundary is well defined). Returns None when the setting has no signals."""
    steps, signals = all_signals(repository, export_id, trajectory_id, threshold, score)
    if not steps or not signals:
        return None
    steps = [int(s) for s in steps]
    n = len(steps)
    names = sorted(signals, key=_signal_order)
    arrays = {name: np.asarray(signals[name], dtype=float) for name in names}

    # Only non-constant signals with enough defined points drive the joint fit; all signals are still
    # reported in the trend matrix. A signal equal to another up to a constant factor (the densities
    # and edges) counts once, in the fit and in the consensus. z-score over each one's defined steps.
    usable = [name for name in names
              if np.isfinite(arrays[name]).sum() >= 4 and not ts.is_constant(arrays[name], "none")]
    usable = [name for name in usable if DUPLICATE_METRICS.get(name) not in usable]
    if not usable:
        return None
    matrix = np.full((n, len(usable)), np.nan)
    for j, name in enumerate(usable):
        col, defined = arrays[name], np.isfinite(arrays[name])
        matrix[defined, j] = (col[defined] - col[defined].mean()) / col[defined].std()
    labels = joint_phase_labels(matrix, method, int(k))

    phases, i = [], 0  # contiguous runs of the shared label = the universal phases
    while i < n:
        if labels[i] is None:
            i += 1
            continue
        j = ahead = i  # undefined steps inside a phase do not end it
        while ahead + 1 < n and labels[ahead + 1] in (labels[i], None):
            ahead += 1
            if labels[ahead] is not None:
                j = ahead
        phases.append({"id": labels[i], "start_index": i, "end_index": j,
                       "start_step": steps[i], "end_step": steps[j]})
        i = j + 1

    signal_rows = []
    for name in names:
        col, defined = arrays[name], np.isfinite(arrays[name])
        z = np.full(n, np.nan)
        if defined.sum() >= 2 and not ts.is_constant(col, "none"):
            z[defined] = (col[defined] - col[defined].mean()) / col[defined].std()
        trends = []
        for phase in phases:
            seg = z[phase["start_index"]:phase["end_index"] + 1]
            direction, delta = _segment_direction(seg[np.isfinite(seg)])
            trends.append({"direction": direction, "delta": delta})
        signal_rows.append({"name": name, "group": _signal_group(name), "trends": trends})

    consensus = []
    if method != "hmm":  # a boundary is only well defined for change-point detectors
        own = {}
        for name in usable:
            ul = phase_labels(arrays[name], method, int(k))
            at = [idx for idx in range(n) if ul[idx] is not None]  # a cut may follow an undefined step
            own[name] = {idx for before, idx in zip(at, at[1:]) if ul[idx] != ul[before]}
        for phase in phases[1:]:
            idx = phase["start_index"]
            agree = sum(1 for name in usable if any(abs(b - idx) <= 1 for b in own[name]))
            consensus.append({"step": steps[idx], "index": idx, "n": agree, "total": len(usable)})

    ref = "behavioral score" if "behavioral score" in signals else usable[0]
    return {"steps": steps, "labels": labels, "phases": phases, "signals": signal_rows,
            "consensus": consensus, "n_fit": len(usable), "n_signals": len(names),
            "reference": {"label": ref, "values": [float(v) if np.isfinite(v) else None for v in arrays[ref]]}}


def grid_signals(repository, threshold, replacement, score="margin"):
    """The RQ3 signals of every setting, [(export row, trajectory id, (steps, signals))]: the input of
    both phase grids, so that the settings are read once."""
    return _each_setting(repository, replacement,
                         lambda export_id, tid: all_signals(repository, export_id, tid, threshold, score))


def grid_phases(repository, threshold, replacement, method="pelt_rbf", k=3, score="margin", settings=None):
    """RQ3 aligned-phase grid: per-step phase labels for every signal × model size, grouped by task.

    One heatmap per task (rows = model×signal, columns = training step). HMM is just another method
    here, so the chosen detector's result is shown across the whole grid. Change-point detectors are
    fast; HMM re-fits every signal in every setting, so this is the slow method by design.
    `settings` is the result of grid_signals, read here when not given."""
    per_task = {}
    for row, tid, (steps, signals) in settings or grid_signals(repository, threshold, replacement, score):
        if not signals:
            continue
        precomputed = hmm_regime_lookup(repository, row.export_id, tid, threshold, k) if method == "hmm" else None
        task = per_task.setdefault(row.task, {"steps": set(), "rows": []})
        task["steps"].update(steps)
        for name, values in signals.items():
            labels = _labels_for(name, values, steps, method, k, precomputed, score)
            task["rows"].append({"model": row.model, "signal": name, "by_step": dict(zip(steps, labels))})
    out = {}
    for task, data in per_task.items():
        common = sorted(data["steps"])
        rows = sorted(data["rows"], key=lambda r: (model_size_key(r["model"]), _signal_order(r["signal"])))
        for row in rows:
            row["labels"] = [row["by_step"].get(step) for step in common]
            del row["by_step"]
        out[task] = {"steps": common, "rows": rows}
    return {"tasks": sorted(out, key=task_key), "per_task": out,
            "method": method, "method_label": PHASE_METHOD_LABELS.get(method, method), "k": k}


def grid_phases_joint(repository, threshold, replacement, method="pelt_rbf", k=3, score="margin", settings=None):
    """RQ3 joint-phase grid: ONE shared segmentation fit across all model sizes at once, per (task,
    signal) — the consensus counterpart to grid_phases (which segments each model independently).

    For each task+signal, every model's representative-trajectory series is stacked onto a common step
    axis (the intersection of steps across models, so coverage is limited by the shortest run) into an
    (n_steps × n_models) matrix; each model column is z-scored so differing scales contribute equally,
    then a single multivariate detector is fit. A boundary here is therefore a transition shared across
    sizes — contrast with the per-model grid to see which sizes diverge. One row per signal (≈17), much
    smaller than the per-model grid (≈170 rows), and cheap enough (~5 tasks × 17 signals) to run live.

    Each per-task entry carries `coverage` (models included, common-step count, and any longer runs that
    were truncated to the intersection) so the honest limits of the joint view are visible.
    `settings` is the result of grid_signals, read here when not given."""
    gathered = {}
    for row, _, (steps, signals) in settings or grid_signals(repository, threshold, replacement, score):
        if not signals:
            continue
        gathered.setdefault(row.task, []).append({"model": row.model, "steps": list(steps), "signals": signals})
    out = {}
    for task, settings in gathered.items():
        settings = sorted(settings, key=lambda s: model_size_key(s["model"]))
        common = sorted(set.intersection(*[set(s["steps"]) for s in settings])) if settings else []
        names = sorted({name for s in settings for name in s["signals"]}, key=_signal_order)
        rows = []
        for name in names:
            columns = []
            for s in settings:
                if name not in s["signals"]:
                    continue
                by_step = dict(zip(s["steps"], s["signals"][name]))
                column = np.asarray([by_step.get(step) for step in common], dtype=float)
                defined = np.isfinite(column)  # undefined steps stay NaN and get no joint phase
                column[defined] = ts._standardize(column) if defined.any() else []  # constant -> zeros
                columns.append(column)
            matrix = np.column_stack(columns) if columns else np.empty((len(common), 0))
            rows.append({"signal": name, "labels": joint_phase_labels(matrix, method, int(k))})
        # Coverage: the intersection is bounded by the shortest runs, so surface how many of the
        # longest run's steps are actually shared and which short runs limit it (honest, not all 10).
        step_counts = {s["model"]: len(set(s["steps"])) for s in settings}
        max_steps = max(step_counts.values()) if step_counts else 0
        limiting = sorted((m for m, c in step_counts.items() if c < max_steps),
                          key=lambda m: step_counts[m])[:3]
        out[task] = {"steps": common, "rows": rows,
                     "coverage": {"models": [s["model"] for s in settings], "n_common": len(common),
                                  "max_steps": max_steps, "step_counts": step_counts, "limiting": limiting}}
    return {"tasks": sorted(out, key=task_key), "per_task": out,
            "method": method, "method_label": PHASE_METHOD_LABELS.get(method, method), "k": k}
