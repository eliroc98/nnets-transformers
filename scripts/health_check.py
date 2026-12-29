"""Scientific health check of the RQ1/RQ2/RQ3 dashboard grid results on real exports.

Runs the actual dashboard grid functions (regression, turnover, composition, overlap, phases) over
the whole model x task grid and flags degenerate or suspicious results — flat trajectories,
rank-deficient regressions, empty hub sets, composition that doesn't sum to one, over-segmenting
change-point detectors, HMM precompute drift, and so on. Lines prefixed with "!" are warnings.

Reads every export, so run it on a compute node (never unshielded on the login node):

    python scripts/health_check.py exports/full
    python scripts/health_check.py exports/full --threshold 0.7 --ablation zero/noising --strict

`--strict` exits non-zero when any warning fires (for CI); by default it always exits 0.
"""
import argparse
import sys

import numpy as np

from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.dashboard import rq
from nnets_transformer.analysis import timeseries as ts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default="exports/full", help="artifact root (default: exports/full)")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--ablation", default="zero/noising", help="replacement condition for the primary pass")
    parser.add_argument("--metric", default="in_strength", help="centrality metric for hub views")
    parser.add_argument("--strict", action="store_true", help="exit non-zero if any warning fires")
    args = parser.parse_args()
    threshold, repl, metric = args.threshold, args.ablation, args.metric

    repo = Repository([args.root])
    frame = rq.latest_full_exports(repo)
    warnings = []

    def warn(message):
        warnings.append(message)
        print("  ! " + message)

    def finite(values):
        values = np.asarray(values, float)
        return values[np.isfinite(values)]

    def pct(x):
        return f"{100*x:.0f}%"

    # ------------------------------------------------------------ coverage / dedup invariant
    print("== coverage & dedup ==")
    print(f"  {len(frame)} settings · {frame.model.nunique()} models · {frame.task.nunique()} tasks")
    if len(frame) != frame.model.nunique() * frame.task.nunique():
        warn(f"grid is not a full {frame.model.nunique()}x{frame.task.nunique()} rectangle ({len(frame)} cells)")
    dups = frame.groupby(["model", "task"]).size()
    if (dups > 1).any():
        warn(f"duplicate (model,task) exports: {dups[dups>1].to_dict()}")
    if repo.problems:
        warn(f"repository problems: {len(repo.problems)}")

    # ------------------------------------------------------------ behavioral signal
    print("\n== behavioral signal health ==")
    constant, lengths, missing = [], [], []
    for row in frame.itertuples():
        tid = rq._representative_trajectory(repo, row.export_id, repl)
        tf = rq._features(repo, row.export_id, tid, threshold) if tid is not None else None
        if tf is None or tf.empty:
            missing.append(f"{row.model}/{row.task}")
            continue
        y = tf.oriented_clean_score.to_numpy(float)
        lengths.append(int(np.sum(~np.isnan(y))))
        if np.nanstd(y) < 1e-9:
            constant.append(f"{row.model}/{row.task}")
    if not lengths:
        warn(f"no settings with {repl} data at threshold {threshold}")
    print(f"  steps/trajectory: min {min(lengths) if lengths else 0} · max {max(lengths) if lengths else 0} "
          f"· <100 steps: {sum(l < 100 for l in lengths)}")
    if constant:
        warn(f"CONSTANT behavioral trajectories ({len(constant)}): {', '.join(constant)}")
    if missing:
        warn(f"missing {repl}/features ({len(missing)}): {', '.join(missing)}")

    # ------------------------------------------------------------ RQ1 regression (rank-aware)
    gs = rq.grid_system(repo, threshold, repl, "difference", 5)
    reg = gs["regression"]
    if not reg["cells"]:
        warn("no full-grid settings to analyse (not the 'full' export collection, or features missing)")
        print(f"\nHEALTH CHECK DONE · {len(warnings)} warning(s)")
        sys.exit(1 if (args.strict and warnings) else 0)
    adj = np.array([c["adj_r2"] for c in reg["cells"].values()], float)
    ranks = np.array([c.get("rank", np.nan) for c in reg["cells"].values()], float)
    coef_all = np.array([v for c in reg["cells"].values() for v in c["coef"].values()], float)
    print("\n== RQ1 topology->performance regression ==")
    print(f"  settings {len(reg['cells'])}/{len(frame)} · predictors {len(reg['predictors'])} · live {pct(reg['live'])}")
    print(f"  adj_R2  min {np.nanmin(adj):.2f} · median {np.nanmedian(adj):.2f} · max {np.nanmax(adj):.2f} "
          f"· NaN(constant-y) {int(np.isnan(adj).sum())} · <0 {int((finite(adj) < 0).sum())}")
    print(f"  rank    median {np.nanmedian(ranks):.0f}/{len(reg['predictors'])} · min {np.nanmin(ranks):.0f} "
          f"(predictors surviving collinearity pruning)")
    mx = np.nanmax(np.abs(coef_all)) if np.isfinite(coef_all).any() else float("nan")
    non_finite = int((~np.isfinite(coef_all)).sum()) - int(np.isnan(coef_all).sum())
    print(f"  |coef|  median {np.nanmedian(np.abs(coef_all)):.2f} · max {mx:.2f} · non-finite(inf) {non_finite}")
    if mx > 50:
        warn(f"RQ1 coefficient magnitude {mx:.0f} is implausibly large (rank-deficiency leak?)")
    alias = {p: 0 for p in reg["predictors"]}
    for cell in reg["cells"].values():
        for p in reg["predictors"]:
            v = cell["coef"].get(p)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                alias[p] += 1
    top_alias = sorted(alias.items(), key=lambda kv: -kv[1])[:6]
    print("  most-aliased predictors: " + ", ".join(f"{p} {pct(n/len(reg['cells']))}" for p, n in top_alias))
    cc = [v for task in gs["crosscorr"]["per_task"].values() for e in task for v in e["values"]]
    ccf = finite(cc)
    print(f"  crosscorr {len(cc)} cells · NaN {len(cc)-len(ccf)} · |corr| median {np.median(np.abs(ccf)):.2f} "
          f"· max {np.max(np.abs(ccf)):.2f}")
    if (np.abs(ccf) > 1.0001).any():
        warn("cross-correlation values exceed 1 (normalization bug)")

    # ------------------------------------------------------------ RQ1 cross-setting (pairs)
    print("\n== RQ1 cross-setting (same-metric across sizes) ==")
    base = frame[frame.task == "ioi"] if (frame.task == "ioi").any() else frame
    ex0 = base.export_id.iloc[0]
    tid0 = rq._representative_trajectory(repo, ex0, repl)
    pairs = rq.cross_setting(repo, ex0, tid0, threshold, "model", "difference")
    if pairs and len(pairs["cols"]) > 1:  # the selected setting is always a column
        print(f"  rows(metrics) {len(pairs['rows'])} · cols(sizes) {len(pairs['cols'])} · unique {len(set(pairs['cols']))}")
        if len(set(pairs["cols"])) != len(pairs["cols"]):
            warn(f"duplicate model columns in cross-setting: {pairs['cols']}")
        pm = finite([v for r in pairs["matrix"] for v in r])
        print(f"  lag0 values: {len(pm)} finite · |r| median {np.median(np.abs(pm)):.2f}" if len(pm) else "  (no finite values)")
    else:
        warn("cross_setting returned no sibling columns")

    # ------------------------------------------------------------ RQ2
    gt = rq.grid_turnover(repo, threshold, repl, 0.95, "difference", 5)
    # Constant churn / constant score cells read as an exact 0 correlation: keep them out of the stats.
    defined = [c for c in gt["cells"].values() if c.get("status", "ok") == "ok"]
    lag0 = finite([c["lag0"] for c in defined])
    signif = sum(abs(c["lag0"]) > c["band"] for c in defined
                 if np.isfinite(c["lag0"]) and np.isfinite(c["band"]))
    print("\n== RQ2 hub turnover <-> score ==")
    print(f"  cells {len(gt['cells'])} ({len(gt['cells']) - len(defined)} undefined: constant churn or score)"
          + (f" · lag0 median {np.median(lag0):.2f} · |lag0| max {np.max(np.abs(lag0)):.2f}" if len(lag0) else "")
          + f" · significant {signif}/{len(defined)}")
    print("  composition fraction-sums + span by hub definition:")
    for q, name in [(0.90, "q.90"), (0.95, "q.95"), (0.99, "q.99"), (rq.ELBOW_QUANTILE, "elbow")]:
        items = rq.grid_composition(repo, threshold, repl, metric, q, "task")
        bad, spans = 0, []
        for item in items:
            piv = item["df"].pivot_table(index="step", columns="type", values="fraction", aggfunc="first").fillna(0)
            if ((piv.sum(axis=1) - 1).abs() > 1e-6).any():
                bad += 1
            spans.append(len(piv))
        print(f"    {name:6s}: {len(items)} settings · steps/plot min {min(spans) if spans else 0} "
              f"max {max(spans) if spans else 0} · fraction-sum!=1 {bad}")
        if bad:
            warn(f"composition {name}: {bad} settings with fractions not summing to 1")
    print("  overlap Jaccard range + empty members:")
    for q, name in [(0.95, "q.95"), (rq.ELBOW_QUANTILE, "elbow")]:
        allvals, empty_members, nmodels = [], 0, 0
        for model in sorted(frame.model.unique(), key=rq.model_size_key):
            export_id = frame[frame.model == model].export_id.iloc[0]
            tid = rq._representative_trajectory(repo, export_id, repl)
            steps = repo.steps(export_id, tid)
            if not steps:
                continue
            ov = rq.hub_overlap_all(repo, export_id, tid, threshold, metric, q, step=steps[len(steps) // 2])
            nmodels += 1
            allvals += finite([v for r in ov["matrix"] for v in r]).tolist()
            if ov["members"] and all(len(v) == 0 for v in ov["members"].values()):
                empty_members += 1
        lo, hi = (min(allvals), max(allvals)) if allvals else (float("nan"), float("nan"))
        print(f"    {name:6s}: Jaccard in [{lo:.2f},{hi:.2f}] over {nmodels} models · empty member-lists {empty_members}")
        if allvals and (lo < -1e-9 or hi > 1 + 1e-9):
            warn(f"overlap {name}: Jaccard outside [0,1] ([{lo:.3f},{hi:.3f}])")
        if empty_members:
            warn(f"overlap {name}: {empty_members} models had empty hub members at mid-training")
    elbows = []
    for suffix in ("pythia-14m", "pythia-410m", "pythia-6.9b"):
        sub = frame[frame.model.str.endswith(suffix)]
        if sub.empty:
            continue
        export_id = sub.export_id.iloc[0]
        tid = rq._representative_trajectory(repo, export_id, repl)
        steps = repo.steps(export_id, tid)
        values, k = rq.scree(repo, export_id, tid, threshold, metric, steps[len(steps) // 2])
        elbows.append((suffix, len(values), k))
    print("  elbow index (mid-training): " + ", ".join(f"{m}: k={k}/{n}" for m, n, k in elbows))
    if any(k is None or k <= 0 or (n and k >= n) for _, n, k in elbows):
        warn("elbow index out of range for some model (<=0 or >= n)")

    # ------------------------------------------------------------ RQ3
    print("\n== RQ3 phase detection (#distinct phases per signal row) ==")
    for method in ["pelt_rbf", "pelt_rbf_log", "binseg", "hmm"]:
        g = rq.grid_phases(repo, threshold, repl, method, 3)
        n = np.array([len({x for x in r["labels"] if x is not None})
                      for t in g["tasks"] for r in g["per_task"][t]["rows"]])
        if not len(n):
            continue
        print(f"  {method:13s}: rows {len(n)} · #phases median {int(np.median(n))} · max {int(n.max())} "
              f"· single-phase {int((n <= 1).sum())} ({pct((n <= 1).mean())})")
        if method == "pelt_rbf" and np.median(n) > 12:
            warn(f"pelt_rbf over-segments (median {int(np.median(n))} phases) — penalty too weak; prefer pelt_rbf_log")
    print("  joint fit across all sizes (#distinct shared phases per signal):")
    for method in ["pelt_rbf", "hmm"]:
        gj = rq.grid_phases_joint(repo, threshold, repl, method, 3)
        rows = [r for t in gj["tasks"] for r in gj["per_task"][t]["rows"]]
        n = np.array([len({x for x in r["labels"] if x is not None}) for r in rows])
        empty = sum(1 for r in rows if not any(x is not None for x in r["labels"]))
        if not len(n):
            warn(f"joint {method}: no signal-rows produced")
            continue
        covs = [gj["per_task"][t]["coverage"] for t in gj["tasks"]]
        common = [c["n_common"] for c in covs] or [0]
        limiting = sorted({m for c in covs for m in c["limiting"]}, key=rq.model_size_key)
        print(f"    {method:9s}: {len(gj['tasks'])} tasks · {len(rows)} signal-rows · common steps/task "
              f"min {min(common)} max {max(common)} · #phases median {int(np.median(n))} max {int(n.max())} "
              f"· single-phase {int((n <= 1).sum())} · failed/empty {empty}")
        if limiting:
            print(f"      intersection limited by short runs: {', '.join(limiting)}")
        if empty:
            warn(f"joint {method}: {empty} signal-rows produced no phases (degenerate fit)")
    print("  HMM precompute vs live fit (spot check):")
    if not repo.available(frame.export_id.iloc[0], "hmm_regimes"):
        print("    hmm_regimes table not built (dashboard falls back to live fit)")
    else:
        mism, checked = 0, 0
        for row in frame.head(5).itertuples():
            tid = rq._representative_trajectory(repo, row.export_id, repl)
            # None when the table is missing or was built with an older regime definition.
            lookup = rq.hmm_regime_lookup(repo, row.export_id, tid, threshold, 3)
            steps, signals = rq.all_signals(repo, row.export_id, tid, threshold)
            for name in ("behavioral score", "num_edges"):
                if lookup and name in lookup and name in signals:
                    stored = [lookup[name].get(int(s)) for s in steps]
                    live = rq.phase_labels(signals[name], "hmm", 3)
                    checked += 1
                    mism += (stored != live)
        print(f"    checked {checked} (setting,signal) pairs · mismatches {mism}")
        if not checked:
            warn("stored HMM regimes are outdated; the dashboard fits live until build_features.py is rerun")
        if mism:
            warn(f"HMM precompute disagrees with live fit in {mism}/{checked} spot checks")

    # ------------------------------------------------------------ other ablations liveness
    print("\n== other ablations (liveness, primary threshold) ==")
    for other in ["mean/noising/position-aligned-example-mean-v1", "donor/noising/resample", "donor/denoising/matched"]:
        live = []
        for row in frame.itertuples():
            tid = rq._representative_trajectory(repo, row.export_id, other)
            tf = rq._features(repo, row.export_id, tid, threshold) if tid is not None else None
            if tf is not None and not tf.empty and "is_live" in tf:
                live.append(float(tf.is_live.mean()))
        if live:
            print(f"  {other:52s}: live {pct(np.mean(live))} over {len(live)} settings")

    print(f"\nHEALTH CHECK DONE · {len(warnings)} warning(s)")
    sys.exit(1 if (args.strict and warnings) else 0)


if __name__ == "__main__":
    main()
