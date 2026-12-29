"""Compact longitudinal feature tables derived from the normalized export.

One row per training step per setting, so the RQ dashboard tabs read whole trajectories
cheaply (bounded Repository.select) instead of re-scanning the large component/edge tables.
Everything here is a pure function of the already-normalized tables, so it can be produced
inline during `normalize` or backfilled onto existing exports (see scripts/build_features.py).
"""
import numpy as np
import pandas as pd

from .longitudinal import role_dynamics_grid, gini, topk_share, hub_composition, ELBOW_QUANTILE
from .timeseries import HMM_VERSION, regime_path
from nnets_transformer.metrics.orientation import orientation

GRAPH_LEVEL = ["num_edges", "density", "active_nodes", "num_nodes",
               "admissible_density", "measurement_coverage"]
GRAPH_KEYS = ["trajectory_id", "threshold", "resolution", "graph_version"]
MIN_LIVE_EDGES = 1
QUANTILES = (.90, .95, .99)
# Hub-set definitions materialised in the feature tables: the linear quantiles plus the elbow top-k
# (ELBOW_QUANTILE sentinel), which spans all training wherever a hub tail exists but is empty on a
# flat distribution (e.g. a centrality that is 0 for every component).
HUB_QUANTILES = (*QUANTILES, ELBOW_QUANTILE)


def _behavioral_metric(behavior):
    """One behavioral metric name per trajectory (constant across steps/interventions)."""
    return behavior.drop_duplicates("trajectory_id").set_index("trajectory_id").metric


def trajectory_features(checkpoints, behavior):
    """Per (trajectory_id, threshold, step): oriented performance, graph-level topology, liveness.

    `is_live` marks settings whose influence network is effectively empty (e.g. donor ablation on
    small models / ioi) so degenerate graphs are never silently analysed as zeros.
    """
    metric = _behavioral_metric(behavior)
    rows = checkpoints.copy()
    rows["oriented_clean_score"] = rows.clean_score * rows.trajectory_id.map(metric).map(orientation)
    rows["is_live"] = (rows.active_nodes > 0) & (rows.num_edges >= MIN_LIVE_EDGES)
    # clean_accuracy / clean_normp are already "higher = more capable" (bounded), so no orientation.
    columns = ["trajectory_id", "threshold", "step", "task", "replacement_condition",
               "clean_score", "oriented_clean_score", "clean_accuracy", "clean_normp", "is_live", *GRAPH_LEVEL]
    return rows[[c for c in columns if c in rows.columns]].reset_index(drop=True)


def metric_features(components, quantiles=HUB_QUANTILES):
    """Per (trajectory_id, threshold, centrality metric, step): concentration + hub dynamics.

    Centrality distribution is summarised by mean/median/max/gini/top5_share; hub size, churn and
    final_jaccard come from the upper-tail role dynamics at each quantile.
    """
    keys = ["trajectory_id", "threshold", "resolution", "graph_version", "metric", "step"]
    agg = components.groupby(keys, dropna=False).value.agg(
        mean="mean", median="median", max="max", gini=gini,
        top5_share=lambda v: topk_share(v, 5)).reset_index()
    role_input = components.copy()
    role_input["run_id"] = role_input.trajectory_id
    roles = role_dynamics_grid(role_input, quantiles).rename(columns={"run_id": "trajectory_id"})
    roles = roles.drop(columns=[c for c in ("members", "tie_policy") if c in roles.columns])
    return roles.merge(agg, on=keys, how="left")


def composition_features(components, inventory, quantiles=HUB_QUANTILES):
    """Per (trajectory_id, threshold, metric, quantile, step, type): hub component-type fractions."""
    role_input = components.copy()
    role_input["run_id"] = role_input.trajectory_id
    parts = [hub_composition(role_input, inventory, q) for q in quantiles]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.rename(columns={"run_id": "trajectory_id"})


PHASE_GRAPH_SIGNALS = ["active_nodes", "num_edges", "density", "admissible_density"]
PHASE_HMM_STATES = (2, 3, 4, 5, 6)
SIGNAL_QUANTILE = 0.95  # mean/median are quantile-independent; pick one to deduplicate


def phase_signal_series(trajectory_features, metric_features):
    """Per (trajectory_id, threshold): {signal_name: (steps, values)} for RQ3 phase detection.

    Matches the dashboard's `all_signals`: behavioral score + graph-level features + each centrality
    metric's mean and median, so precomputed and on-the-fly phase labels use identical inputs.
    """
    graph = [c for c in PHASE_GRAPH_SIGNALS if c in trajectory_features.columns]
    metric = metric_features[metric_features["quantile"] == SIGNAL_QUANTILE] \
        if "quantile" in metric_features.columns else metric_features
    out = {}
    for (tid, threshold), group in trajectory_features.groupby(["trajectory_id", "threshold"]):
        group = group.sort_values("step")
        steps = group.step.astype(int).tolist()
        signals = {"behavioral score": group.oriented_clean_score.to_numpy(float)}
        # Capability variants as their own signals so the precomputed regimes (and RQ3 phase detection)
        # cover whichever score type the user selects. Guarded so older exports without them still work.
        if "clean_normp" in group.columns:
            signals["capability: P(correct)"] = group.clean_normp.to_numpy(float)
        if "clean_accuracy" in group.columns and group.clean_accuracy.notna().any():
            signals["capability: accuracy"] = group.clean_accuracy.to_numpy(float)
        for column in graph:
            signals[column] = group[column].to_numpy(float)
        rows = metric[(metric.trajectory_id == tid) & (metric.threshold == threshold)]
        for stat in ("mean", "median"):
            if not rows.empty and stat in rows.columns:
                pivot = rows.pivot_table(index="step", columns="metric", values=stat, aggfunc="first").reindex(steps)
                for name in pivot.columns:
                    signals[f"{name} ({stat})"] = pivot[name].to_numpy(float)
        out[(tid, threshold)] = (steps, signals)
    return out


def _hmm_fit_one(task):
    """One HMM regime-path fit (module-level so it is picklable for a process pool)."""
    tid, threshold, name, clean, n_states, steps = task
    try:
        labels = regime_path(clean, n_states=n_states)
    except Exception:
        labels = [0] * len(clean)
    return {"trajectory_id": tid, "threshold": float(threshold), "signal": name,
            "n_states": int(n_states), "steps": list(map(int, steps)),
            "states": list(map(int, labels)), "version": HMM_VERSION}


def hmm_regime_features(trajectory_features, metric_features, states=PHASE_HMM_STATES, jobs=1):
    """Precompute HMM regime paths per (trajectory_id, threshold, signal, n_states).

    HMM is the only phase detector too slow to run on render (~0.3 s per fit); materialising it here
    lets the RQ3 grid read instead of refit. Deterministic (fixed seed), so stored paths equal the
    live fit. The change-point detectors stay cheap and are left to run on demand.

    The fits are independent, so `jobs > 1` spreads them across a process pool. `pool.map` preserves
    order, so the output is identical to the sequential path regardless of worker count.
    """
    tasks = []
    for (tid, threshold), (steps, signals) in phase_signal_series(trajectory_features, metric_features).items():
        for name, values in signals.items():
            values = np.asarray(values, dtype=float)
            defined = np.isfinite(values)  # undefined checkpoints get no regime, as in the live fit
            if defined.sum() < 4:
                continue
            kept = [step for step, ok in zip(steps, defined) if ok]
            for n_states in states:
                tasks.append((tid, threshold, name, values[defined], n_states, kept))
    if jobs and jobs > 1 and len(tasks) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        # "spawn" (not fork): the caller has already touched BLAS/pyarrow thread pools, and forking
        # that state deadlocks. Spawn starts clean workers; worker fns are module-level so they import.
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(_hmm_fit_one, tasks, chunksize=max(1, len(tasks) // (jobs * 4) or 1)))
    else:
        rows = [_hmm_fit_one(task) for task in tasks]
    return pd.DataFrame(rows, columns=["trajectory_id", "threshold", "signal", "n_states", "steps", "states", "version"])


def feature_tables(tables, quantiles=HUB_QUANTILES):
    """Build the three RQ feature tables from a normalized `tables` dict."""
    return {"trajectory_features": trajectory_features(tables["checkpoints"], tables["behavior"]),
            "trajectory_metric_features": metric_features(tables["components"], quantiles),
            "hub_composition": composition_features(tables["components"], tables["inventory"], quantiles)}
