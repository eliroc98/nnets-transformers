"""Assemble precomputed feature tables and run the light per-setting RQ statistics.

Kept out of app.py so the orchestration is testable and the callbacks stay thin. Every read goes
through the bounded Repository.select; the heavy per-step aggregation was done offline by
scripts/build_features.py, so these functions only touch compact trajectories.
"""
import numpy as np
import pandas as pd

from nnets_transformer.analysis import timeseries as ts
from nnets_transformer.analysis.longitudinal import jaccard, elbow_index

GRAPH_FEATURES = ["active_nodes", "num_edges", "density", "admissible_density"]
PHASE_SIGNALS = ("behavioral score", "edges", "density", "hub turnover")


def _features(repository, export_id, trajectory_id, threshold):
    frame = repository.select(export_id, "trajectory_features", trajectory_id, threshold=threshold)
    return frame.sort_values("step") if not frame.empty else frame


def _match_trajectory(repository, export_id, replacement, graph_version, resolution):
    """The trajectory in another export matching this ablation (and graph/resolution if possible)."""
    traj = repository.trajectories(export_id)
    key = "replacement_condition" if "replacement_condition" in traj else "replacement"
    match = traj[(traj[key] == replacement) & (traj.get("graph_version") == graph_version)
                 & (traj.get("resolution") == resolution)]
    if match.empty:
        match = traj[traj[key] == replacement]
    return match.trajectory_id.iloc[0] if not match.empty else None


def topology_columns(tf, mf):
    """Graph-level features + per-centrality-metric mean, each reindexed onto the behavioral steps."""
    steps = tf.step.tolist()
    base = tf.set_index("step")
    columns = {name: base[name].reindex(steps).to_numpy(float) for name in GRAPH_FEATURES if name in base}
    if not mf.empty:
        means = mf.pivot_table(index="step", columns="metric", values="mean", aggfunc="first")
        for metric in means.columns:
            columns[f"{metric} (mean)"] = means[metric].reindex(steps).to_numpy(float)
    return steps, columns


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


def cross_setting(repository, export_id, trajectory_id, threshold, axis="task", method="difference"):
    """RQ1: cross-correlate the same graph feature between this setting and its siblings.

    axis='task' holds the model fixed and varies task; axis='model' holds the task fixed.
    """
    _, model, task = repository.identify(export_id)
    frame = repository.exports_frame()
    current = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
    replacement = current.get("replacement_condition") or current.get("replacement")
    graph_version, resolution = current.get("graph_version"), current.get("resolution")
    tf0 = _features(repository, export_id, trajectory_id, threshold)
    if tf0.empty:
        return None
    others = frame[(frame.model == model) & (frame.task != task)] if axis == "task" \
        else frame[(frame.task == task) & (frame.model != model)]
    column = "task" if axis == "task" else "model"
    base0, cols, columns = tf0.set_index("step"), [], {}
    for _, other in others.iterrows():
        tid = _match_trajectory(repository, other.export_id, replacement, graph_version, resolution)
        if tid is None:
            continue
        tfo = _features(repository, other.export_id, tid, threshold)
        if not tfo.empty:
            cols.append(str(other[column]))
            columns[str(other[column])] = tfo.set_index("step")
    features = [f for f in GRAPH_FEATURES if f in base0]
    matrix, band = [], 0.2
    for feature in features:
        row = []
        for label in cols:
            other = columns[label]
            if feature not in other:
                row.append(float("nan"))
                continue
            steps = sorted(set(base0.index) & set(other.index))
            out = ts.cross_correlation(base0[feature].reindex(steps).to_numpy(float),
                                       other[feature].reindex(steps).to_numpy(float), 0, method)
            band = out["band"]
            row.append(out["lag0"])
        matrix.append(row)
    return {"matrix": matrix, "rows": features, "cols": cols, "band": band}


def hub_turnover(repository, export_id, trajectory_id, threshold, metric, quantile=.95, method="difference"):
    """RQ2: churn vs behavioral score, with their prewhitened cross-correlation."""
    mf = repository.select(export_id, "trajectory_metric_features", trajectory_id,
                           threshold=threshold, metric=metric, quantile=quantile)
    if mf.empty:
        return pd.DataFrame(), None
    rows = mf.sort_values("step")[["step", "churn", "size"]]
    tf = _features(repository, export_id, trajectory_id, threshold)
    if not tf.empty:
        rows = rows.merge(tf[["step", "oriented_clean_score"]].drop_duplicates("step"), on="step", how="left")
    cc = None
    if "oriented_clean_score" in rows and rows.churn.notna().sum() > 5:
        churn = np.nan_to_num(rows.churn.to_numpy(float))
        cc = ts.cross_correlation(churn, rows.oriented_clean_score.to_numpy(float), 5, method)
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


def _members_by_step(repository, export_id, trajectory_id, threshold, metric):
    roles = repository.select(export_id, "roles", trajectory_id, threshold=threshold, metric=metric)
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


def phase_signals(repository, export_id, trajectory_id, threshold, metric):
    """Named trajectories used for RQ3 phase detection (behavioral, topology, hub turnover)."""
    tf = _features(repository, export_id, trajectory_id, threshold)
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


def phases(repository, export_id, trajectory_id, threshold, metric, signal, n_states=3):
    """RQ3: change points for every signal (for the aligned strips) + regimes for the chosen one."""
    steps, signals = phase_signals(repository, export_id, trajectory_id, threshold, metric)
    if not signals:
        return None
    chosen = signals.get(signal, next(iter(signals.values())))
    strip_breaks = {name: ts.change_points(values) for name, values in signals.items()}
    states = ts.hmm_regimes(chosen, n_states=n_states)["states"]
    return {"steps": steps, "values": chosen, "breaks": strip_breaks.get(signal, ts.change_points(chosen)),
            "strip_breaks": strip_breaks, "states": states, "label": signal}
