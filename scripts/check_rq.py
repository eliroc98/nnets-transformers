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
    _fig(figures.rq1_lag_overview(rq.lag_overview(grid["crosscorr"])))
    _fig(figures.rq1_lag_metric(grid["crosscorr"], "num_edges"))
    print("RQ1 crosscorr tasks:", grid["crosscorr"]["tasks"])

    th_grid = rq.grid_topology_hub(repository, threshold, repl, "ar1")
    thr_reg = th_grid["regression"]
    n_churn = sum(p.startswith(rq.HUB_CHURN_PREFIX) for p in thr_reg["predictors"])
    n_comp = sum(p.startswith(rq.HUB_COMP_PREFIX) for p in thr_reg["predictors"])
    print(f"Topology+Hub grid: {thr_reg['n_settings']} settings · {len(thr_reg['predictors'])} predictors "
          f"({n_churn} churn, {n_comp} composition) · live {thr_reg['live']:.2f}")
    assert figures.rq1_regression_table(thr_reg) is not None
    assert figures.rq1_equations(thr_reg, "ar1") is not None
    coefs = rq.setting_coefficients(thr_reg, threshold, repl)
    assert figures.coefficient_distributions(coefs, "coef dist") is not None
    print(f"Topology+Hub coefficient distributions: {len(coefs['coefs'])} predictors pooled over "
          f"{coefs['n_settings']} settings")
    sig = rq.significant_hub_signals(repository, export_id, trajectory_id, threshold, method="ar1")
    _, sigs = rq.all_signals(repository, export_id, trajectory_id, threshold)
    print(f"Topology+Hub phase signals: {len(sig)} significant hub predictors={sig} · "
          f"{sum(rq.is_hub_predictor(s) for s in sigs)} folded into all_signals")

    pairs = rq.cross_setting(repository, export_id, trajectory_id, threshold, "task")
    print("RQ1 cross-task cols:", pairs and pairs["cols"], "· rows:", pairs and len(pairs["rows"]))
    if pairs:
        _fig(figures.rq1_pairs(pairs["matrix"], pairs["rows"], pairs["cols"], pairs["band"], "x", pairs["selected"]))
    for axis in ("task", "model"):
        _fig(figures.rq1_pairs_all(rq.cross_setting_all(repository, threshold, repl, axis), axis))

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
    assert figures.rq2_equations(tgrid, "turnover") is not None
    print(f"RQ2 turnover regression: {tgrid['regression']['n_settings']} settings")
    for task in tgrid["crosscorr"]["tasks"]:
        _fig(figures.rq1_crosscorr_task(task, tgrid["crosscorr"]["per_task"][task],
                                        tgrid["crosscorr"]["lags"], title=f"RQ2 turnover · {task}"))
    items = rq.grid_composition(repository, threshold, repl, metric, 0.95, "task")
    print(f"RQ2 grid composition: {len(items)} plots (order=task)")
    _fig(figures.rq2_composition_grid(items, "task"))
    cgrid = rq.grid_composition_dynamics(repository, threshold, repl, metric, 0.95, "difference", 5)
    print(f"RQ2 composition dynamics: {len(cgrid['cells'])} cells · {len(cgrid['tasks'])} tasks · "
          f"types {cgrid['metrics']}")
    assert figures.rq2_turnover_table(cgrid, quantity="hub composition fraction") is not None
    assert figures.rq2_equations(cgrid, "composition") is not None
    for task in cgrid["crosscorr"]["tasks"]:
        _fig(figures.rq1_crosscorr_task(task, cgrid["crosscorr"]["per_task"][task],
                                        cgrid["crosscorr"]["lags"], title=f"RQ2 composition ↔ score · {task}"))
    elbow_items = rq.grid_composition(repository, threshold, repl, metric, rq.ELBOW_QUANTILE, "model")
    elbow_steps = max((len(it["df"].step.unique()) for it in elbow_items), default=0)
    print(f"RQ2 grid composition (elbow top-k): {len(elbow_items)} plots · max steps/plot {elbow_steps}")
    _fig(figures.rq2_composition_grid(elbow_items, "model"))
    _fig(figures.rq2_scree(values, rq.ELBOW_QUANTILE, 10, elbow, steps[len(steps) // 2]))
    allpairs = rq.hub_overlap_all(repository, export_id, trajectory_id, threshold, metric, 0.95,
                                  step=steps[len(steps) // 2])
    print(f"RQ2 overlap-all: {len(allpairs['pairs'])} pairs · {len(allpairs['steps'])} steps · "
          f"members tasks {list(allpairs['members'])}")
    _fig(figures.rq2_overlap_heatmap(allpairs))
    assert figures.rq2_members_table(allpairs, metric, 0.95) is not None
    elbow_overlap = rq.hub_overlap_all(repository, export_id, trajectory_id, threshold, metric,
                                       rq.ELBOW_QUANTILE, step=steps[len(steps) // 2])
    print(f"RQ2 overlap-all (elbow roles): {len(elbow_overlap['pairs'])} pairs · "
          f"members tasks {list(elbow_overlap['members'])}")
    _fig(figures.rq2_overlap_heatmap(elbow_overlap))
    assert figures.rq2_members_table(elbow_overlap, metric, rq.ELBOW_QUANTILE) is not None

    for method in ("pelt_rbf", "pelt_l2", "pelt_rbf_log", "binseg", "hmm"):
        detail = rq.phase_detail(repository, export_id, trajectory_id, threshold, "behavioral score", method, 3)
        assert len(detail["labels"]) == len(detail["steps"]), (method, len(detail["labels"]), len(detail["steps"]))
        _fig(figures.rq3_phase_plot(detail["steps"], detail["values"], detail["labels"], detail["label"], method))
    print("RQ3 phase_detail: all 5 detectors OK")
    grid = rq.grid_phases(repository, threshold, repl, "pelt_rbf", 3)
    nrows = sum(len(grid["per_task"][t]["rows"]) for t in grid["tasks"])
    print(f"RQ3 grid (pelt_rbf): {len(grid['tasks'])} tasks · {nrows} rows")
    for task in grid["tasks"]:
        _fig(figures.rq3_phase_grid_task(task, grid["per_task"][task]["rows"],
                                         grid["per_task"][task]["steps"], grid["method_label"]))
    lookup = rq.hmm_regime_lookup(repository, export_id, trajectory_id, threshold, 3)
    print(f"RQ3 HMM precompute table available: {repository.available(export_id, 'hmm_regimes')} · "
          f"signals in lookup: {None if lookup is None else len(lookup)}")
    import time as _t
    _start = _t.perf_counter()
    hmm_grid = rq.grid_phases(repository, threshold, repl, "hmm", 3)
    print(f"RQ3 grid (hmm): {sum(len(hmm_grid['per_task'][t]['rows']) for t in hmm_grid['tasks'])} rows "
          f"in {_t.perf_counter()-_start:.1f}s (reads precompute when present)")
    _fig(figures.rq3_phase_grid_task(hmm_grid["tasks"][0],
                                     hmm_grid["per_task"][hmm_grid["tasks"][0]]["rows"],
                                     hmm_grid["per_task"][hmm_grid["tasks"][0]]["steps"], hmm_grid["method_label"]))
    for method in ("pelt_rbf", "hmm"):
        joint = rq.grid_phases_joint(repository, threshold, repl, method, 3)
        njrows = sum(len(joint["per_task"][t]["rows"]) for t in joint["tasks"])
        coverage = []
        for task in joint["tasks"]:
            cov = joint["per_task"][task]["coverage"]
            coverage.append(f"{task}:{cov['n_common']}steps/{len(cov['models'])}sizes")
        print(f"RQ3 joint grid ({method}): {len(joint['tasks'])} tasks · {njrows} signal-rows · "
              + ", ".join(coverage))
        for task in joint["tasks"]:
            _fig(figures.rq3_joint_grid_task(task, joint["per_task"][task]["rows"],
                                             joint["per_task"][task]["steps"], joint["method_label"],
                                             coverage=joint["per_task"][task]["coverage"]))
    print("ALL RQ PATHS OK")


if __name__ == "__main__":
    main()
