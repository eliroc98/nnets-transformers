"""Smoke-check the RQ dashboard data path on real exports (no browser).

Builds the app (validates layout + callback registration) and runs every RQ computation and
figure builder for one export, printing shapes. Run on a compute node or shielded; never
unshielded on login2ng.

    python scripts/check_rq.py exports/full
"""
import sys

import plotly.graph_objects as go

from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.dashboard.app import create_app
from nnets_transformer.dashboard import rq, figures


def _fig(obj):
    assert isinstance(obj, go.Figure), type(obj)
    return obj


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "exports/full"
    repository = Repository([root])
    create_app(repository, {})
    print("app built; layout + callbacks registered")

    export_id = repository.exports_frame().export_id.iloc[0]
    trajectories = repository.trajectories(export_id)
    # Prefer a non-degenerate ablation (robust graphs) so the live path is exercised.
    live = trajectories[trajectories.replacement_condition.astype(str).str.contains("zero/noising")]
    trajectory_id = (live if not live.empty else trajectories).trajectory_id.iloc[0]
    replacement = repository.trajectories(export_id).set_index("trajectory_id").loc[trajectory_id]
    print("trajectory replacement:", replacement.get("replacement_condition"))
    thresholds = repository.thresholds(export_id, trajectory_id)
    threshold = 0.7 if 0.7 in thresholds else thresholds[-1]
    metrics = repository.metrics(export_id, trajectory_id)
    metric = "in_strength" if "in_strength" in metrics else metrics[0]
    steps = repository.steps(export_id, trajectory_id)
    print(f"export {export_id} · metric {metric} · {len(steps)} steps · threshold {threshold}")

    system = rq.topology_system(repository, export_id, trajectory_id, threshold)
    print(f"RQ1 adj_r2={system['result']['adj_r2']:.3f} regressors={len(system['cc'])} live={system['live']:.2f}")
    _fig(figures.rq1_system(system["result"], system["steps"]))
    _fig(figures.rq1_crosscorr(system["cc"], system["band"]))

    repl = replacement.get("replacement_condition") or replacement.get("replacement")
    grid = rq.grid_system(repository, threshold, repl, "difference", 5)
    reg = grid["regression"]
    print(f"RQ1 grid regression: {reg['n_settings']} settings · {len(reg['tasks'])} tasks · "
          f"{len(reg['models'])} sizes · {len(reg['predictors'])} predictors · live {reg['live']:.2f}")
    assert figures.rq1_regression_table(reg) is not None
    for task in grid["crosscorr"]["tasks"]:
        _fig(figures.rq1_crosscorr_task(task, grid["crosscorr"]["per_task"][task], grid["crosscorr"]["lags"]))
    print("RQ1 crosscorr tasks:", grid["crosscorr"]["tasks"])

    pairs = rq.cross_setting(repository, export_id, trajectory_id, threshold, "task")
    print("RQ1 cross-task cols:", pairs and pairs["cols"], "· rows:", pairs and len(pairs["rows"]))
    if pairs:
        _fig(figures.rq1_pairs(pairs["matrix"], pairs["rows"], pairs["cols"], pairs["band"], "x"))

    rows, cc = rq.hub_turnover(repository, export_id, trajectory_id, threshold, metric)
    print(f"RQ2 turnover rows={len(rows)} churn↔score lag0={cc and round(cc['lag0'], 2)}")
    _fig(figures.rq2_turnover(rows))
    values, elbow = rq.scree(repository, export_id, trajectory_id, threshold, metric, steps[len(steps) // 2])
    print(f"RQ2 scree n={len(values)} elbow={elbow}")
    _fig(figures.rq2_scree(values, .95, 10, elbow, steps[len(steps) // 2]))
    composition = rq.composition(repository, export_id, trajectory_id, threshold, metric)
    print(f"RQ2 composition rows={len(composition)} types={sorted(composition.type.unique()) if not composition.empty else []}")
    _fig(figures.rq2_composition(composition))
    overlap = rq.hub_overlap(repository, export_id, trajectory_id, threshold, metric)
    print("RQ2 overlap pairs:", list(overlap))
    _fig(figures.rq2_overlap(overlap))

    tgrid = rq.grid_turnover(repository, threshold, repl, 0.95, "difference", 5)
    print(f"RQ2 grid turnover: {len(tgrid['cells'])} cells · {len(tgrid['tasks'])} tasks · "
          f"{len(tgrid['models'])} sizes · metrics {tgrid['metrics']}")
    assert figures.rq2_turnover_table(tgrid) is not None
    for task in tgrid["crosscorr"]["tasks"]:
        _fig(figures.rq1_crosscorr_task(task, tgrid["crosscorr"]["per_task"][task],
                                        tgrid["crosscorr"]["lags"], title=f"RQ2 turnover · {task}"))
    items = rq.grid_composition(repository, threshold, repl, metric, 0.95, "task")
    print(f"RQ2 grid composition: {len(items)} plots (order=task)")
    _fig(figures.rq2_composition_grid(items, "task"))
    allpairs = rq.hub_overlap_all(repository, export_id, trajectory_id, threshold, metric, 0.95,
                                  step=steps[len(steps) // 2])
    print(f"RQ2 overlap-all: {len(allpairs['pairs'])} pairs · {len(allpairs['steps'])} steps · "
          f"members tasks {list(allpairs['members'])}")
    _fig(figures.rq2_overlap_heatmap(allpairs))
    assert figures.rq2_members_table(allpairs, metric, 0.95) is not None

    phases = rq.phases(repository, export_id, trajectory_id, threshold, metric, "behavioral score")
    print(f"RQ3 breaks={phases['breaks']} signals={list(phases['strip_breaks'])} states={len(set(phases['states']))}")
    _fig(figures.rq3_changepoints(phases["steps"], phases["values"], phases["breaks"], "behavioral score"))
    _fig(figures.rq3_strips(phases["strip_breaks"], phases["steps"]))
    _fig(figures.rq3_regimes(phases["steps"], phases["values"], phases["states"], "behavioral score"))
    print("ALL RQ PATHS OK")


if __name__ == "__main__":
    main()
