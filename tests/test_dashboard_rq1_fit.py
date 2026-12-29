"""RQ1 equation view and fit-quality analysis on a synthetic grid (no exports, no torch)."""
import math
import unittest

try:
    import dash  # noqa: F401
    HAVE_DASH = True
except ImportError:
    HAVE_DASH = False

MODELS = ["EleutherAI/pythia-14m", "EleutherAI/pythia-160m", "EleutherAI/pythia-1b", "EleutherAI/pythia-12b"]
PREDICTORS = ["num_edges", "density", "pagerank (mean)", "pagerank (median)"]


def _cell(r2, final, coef, t, status=None):
    return {"coef": dict(zip(PREDICTORS, coef)), "t": dict(zip(PREDICTORS, t)),
            "status": status or {p: "kept" for p in PREDICTORS}, "adj_r2": r2, "n": 100, "rank": 3,
            "init_score": 0.0, "final_score": final}


def _regression():
    nan = float("nan")
    cells = {}
    for i, model in enumerate(MODELS):
        # task "a": R² and performance both rise with size; task "b": R² falls, performance in other units.
        cells[("a", model)] = _cell(.1 + .2 * i, .2 + .2 * i, [.5, nan, -.3, .05], [3.0, nan, -2.5, .4],
                                    status={"num_edges": "kept", "density": "aliased",
                                            "pagerank (mean)": "kept", "pagerank (median)": "kept"})
        cells[("b", model)] = _cell(.8 - .2 * i, 10 + 5 * i, [.1, .2, .3, .4], [1, 1, 1, 1])
    cells[("c", MODELS[0])] = _cell(nan, 1.0, [nan] * 4, [nan] * 4)  # constant score
    return {"cells": cells, "models": MODELS, "tasks": ["a", "b", "c"], "predictors": PREDICTORS,
            "n_settings": len(cells), "live": 1.0}


@unittest.skipUnless(HAVE_DASH, "dashboard extras not installed")
class RQ1FitQuality(unittest.TestCase):
    def test_within_task_rank_correlations(self):
        from nnets_transformer.dashboard import rq
        fit = rq.fit_quality(_regression())
        self.assertEqual(fit["n"], 8)  # the constant-score setting has no adjusted R²
        self.assertAlmostEqual(fit["per_task"]["a"]["size_r2"]["rho"], 1.0)
        self.assertAlmostEqual(fit["per_task"]["b"]["size_r2"]["rho"], -1.0)
        self.assertAlmostEqual(fit["pooled"]["size_r2"]["rho"], 0.0, places=6)  # opposite tasks cancel
        self.assertAlmostEqual(fit["pooled"]["size_perf"]["rho"], 1.0)
        perf = {(p["task"], p["model"]): p["perf"] for p in fit["points"]}
        self.assertEqual(perf[("a", MODELS[0])], 0.0)
        self.assertEqual(perf[("b", MODELS[-1])], 1.0)  # min-max within task despite unit change
        self.assertEqual(rq.fit_quality({"cells": {}})["n"], 0)

    def test_table_header_counts_significant_configurations(self):
        from nnets_transformer.dashboard import figures
        text = str(figures.rq1_regression_table(_regression()))
        self.assertIn("' (4/8 · '", text); self.assertIn("'+4'", text)  # num_edges: |t| = 3 in the four task-a settings, of 8 fitted
        self.assertIn("' (0/8 · '", text)  # density: aliased in a, |t| = 1 in b (constant c excluded)

    def test_equations_colour_and_grey_out(self):
        from nnets_transformer.dashboard import figures, rq
        view = figures.rq1_equations(_regression(), "difference")
        text = str(view)
        self.assertIn("Δ score = ", text)
        self.assertIn("constant behavioral score", text)
        self.assertIn("density (aliased)", text)  # left-out predictor named in the tooltip
        colors = figures._term_colors(PREDICTORS)
        self.assertEqual(len(colors), 3)  # mean/median of pagerank share a hue
        self.assertIn(colors["num_edges"], text)  # |t| = 3 -> coloured
        self.assertIn("(n.s.)", text)  # |t| <= 2 -> greyed out
        figure = figures.rq1_fit_quality(rq.fit_quality(_regression()), dark=True)
        # Left: band + line per task, right: markers per task; mean band + line in both.
        self.assertEqual(len(figure.data), 10)
        self.assertTrue(all(not math.isnan(y) for trace in figure.data for y in trace.y if y is not None))
        by_size = next(t for t in figure.data if t.name == figures.MEAN_NAME)
        self.assertAlmostEqual(by_size.y[0], .45)  # .1 in task a, .8 in task b
        self.assertAlmostEqual(by_size.customdata[0][0], .7 / 2 ** .5)
        by_perf = [t for t in figure.data if t.name == figures.MEAN_NAME][1]
        self.assertEqual([count for _, count in by_perf.customdata], [2, 2, 2, 2])  # so every bin has an SD

    def test_explained_variance_sds(self):
        import numpy as np
        from nnets_transformer.analysis import timeseries as ts
        from nnets_transformer.dashboard import figures, rq
        rng = np.random.default_rng(0)
        x = {"num_edges": rng.normal(size=40), "density": rng.normal(size=40)}
        y = x["num_edges"] - .5 * x["density"] + rng.normal(size=40)
        for method in rq.PREWHITEN_METHODS:
            result = ts.standardized_ols(y, x, method)
            parts = rq._fit_contributions(result, x, method)
            for name, coef in zip(result["names"], result["coef"]):  # same correlation as the per-setting plot
                self.assertAlmostEqual(parts[name], coef * rq._cross_correlation(x[name], y, 0, method)["lag0"])
        models = MODELS[:2]
        grid = {"regression": {"cells": {("a", models[0]): {"coef": {"num_edges": .5, "density": float("nan")}},
                                         ("a", models[1]): {"coef": {"num_edges": .1, "density": .4}}},
                               "models": models, "tasks": ["a"]},
                "crosscorr": {"lags": [0], "per_task": {"a": [{"model": m, "metric": p, "values": [1.0]}
                                                             for m in models for p in ("num_edges", "density")]}}}
        contrib = rq.coefficient_contributions(grid)
        self.assertAlmostEqual(dict(contrib["overall"])["density"], .2)  # left out of one setting: 0 there
        self.assertAlmostEqual(contrib["overall_sd"]["density"], .4 / 2 ** .5)
        overall = figures.explained_variance_overall(contrib)
        self.assertEqual(len(overall.data[0].error_x.array), 2)

    def test_relative_weights_split_r2(self):
        import numpy as np
        from nnets_transformer.analysis import timeseries as ts
        from nnets_transformer.dashboard import rq
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(2, 200))
        x = {"num_edges": a, "active_nodes": a + .3 * b, "pagerank (mean)": rng.normal(size=200), "density": np.ones(200)}
        y = a - .8 * x["active_nodes"] + rng.normal(size=200)
        for method in rq.PREWHITEN_METHODS:
            result = ts.standardized_ols(y, x, method)
            weights = rq.relative_weights(result, x, method)
            self.assertEqual(set(weights), set(result["kept"]))  # the constant one has no part
            self.assertTrue(all(w >= 0 for w in weights.values()))
            r2 = 1 - np.sum((result["y"] - result["fitted"]) ** 2) / np.sum(result["y"] ** 2)
            self.assertAlmostEqual(sum(weights.values()), r2, places=6)
        self.assertEqual(rq.relative_weights(ts.standardized_ols(np.ones(200), x, "none"), x, "none"), {})

    def test_explained_shares_stack_to_100(self):
        from nnets_transformer.dashboard import figures, rq
        regression = _regression()
        for cell in regression["cells"].values():
            cell["weights"] = {name: .1 for name, t in cell["t"].items() if not math.isnan(t)}
        data = rq.explained_shares(regression)
        self.assertNotIn(("c", MODELS[0]), data["settings"])  # constant score: no fit
        self.assertEqual(data["predictors"], ["num_edges", "pagerank (mean)"])
        self.assertAlmostEqual(data["settings"]["a", MODELS[0]]["shares"]["num_edges"], 1 / 3)
        self.assertAlmostEqual(data["settings"]["b", MODELS[0]]["rest"], 1)  # nothing significant
        for dark in (False, True):
            figure = figures.explained_variance_grid(data, dark=dark)
            bars = [trace for trace in figure.data if trace.type == "bar"]
            for axis in {bar.yaxis for bar in bars}:
                for i in range(len(MODELS)):
                    self.assertAlmostEqual(sum(bar.y[i] or 0 for bar in bars if bar.yaxis == axis), 100)
        names = [*regression["predictors"], *rq.HUB_CHURN_NAMES,
                 *(rq.hub_comp_name(m, s) for m in rq.CENTRALITY_METRICS for s in figures._SITE_ALIASES)]
        for dark in (False, True):
            self.assertEqual(len(set(figures._share_colors(names, dark).values())), len(names))
        self.assertTrue(figures.explained_variance_grid(rq.explained_shares({**regression, "cells": {}})).layout)

    def test_significant_overlap(self):
        import numpy as np
        from nnets_transformer.dashboard import figures, rq
        def cell(*significant):
            return {"t": {name: 3.0 if name in significant else (float("nan") if name == "density" else .5)
                          for name in PREDICTORS}}
        e, m, d = "num_edges", "pagerank (mean)", "pagerank (median)"
        regression = {"tasks": ["a", "b"], "models": MODELS[:3], "cells": {
            ("a", MODELS[0]): cell(e, m), ("b", MODELS[0]): cell(e, d),  # 1 of 3
            ("a", MODELS[1]): cell(e), ("b", MODELS[1]): cell(e),  # 1 of 1
            ("a", MODELS[2]): cell(), ("b", MODELS[2]): cell()}}  # undefined, not 0 or 1
        overlap = rq.significant_overlap(regression)
        tasks = overlap["task"]
        self.assertAlmostEqual(tasks["matrix"][1, 0], 2 / 3)
        self.assertEqual(tasks["n"][1, 0], 2)
        self.assertTrue(np.isnan(tasks["matrix"][0, 0]))
        self.assertAlmostEqual(overlap["model"]["matrix"][1, 0], .5)  # {e, m} vs {e}, {e, d} vs {e}
        # Drawing 1 of 3 twice: the same one with probability 1/3.
        self.assertAlmostEqual(rq._chance_jaccard({e}, {m}, {e, m, d}, {e, m, d}), 1 / 3)
        self.assertAlmostEqual(rq._chance_jaccard({e}, {m}, {e}, {m}), 0)
        figure = figures.significant_overlap_heatmaps(overlap, dark=True)
        self.assertEqual([np.shape(trace.z) for trace in figure.data], [(1, 1), (2, 2)])
        self.assertTrue(np.isnan(figure.data[1].z[0][1]))  # only one triangle
        self.assertIn("expected by chance", figures.significant_overlap_note(overlap))

    def test_shared_sets_match_brute_force(self):
        import itertools
        import numpy as np
        from nnets_transformer.dashboard import figures, rq
        rng = np.random.default_rng(1)
        names = rq.HUB_CHURN_NAMES + ["num_edges", "active_nodes"]
        baskets = [set(rng.choice(names, rng.integers(0, 7), replace=False).tolist()) for _ in range(15)]
        for size in range(1, 6):
            counts = {c: sum(b.issuperset(c) for b in baskets) for c in itertools.combinations(sorted(names), size)}
            best = max(counts.values())
            expected = {frozenset(c) for c, n in counts.items() if n == best} if best > 1 else set()
            support, found = rq._best_sets(baskets, size)
            self.assertEqual((support, {frozenset(f) for f in found}, len(found)), (best if best > 1 else 0, expected, len(expected)))
        shared = rq.shared_sets(_regression(), draws=20)
        # Task a: num_edges (+) and mean PageRank (-) are both significant at the four sizes, task b has none.
        self.assertEqual([(row["size"], row["support"]) for row in shared["rows"]], [(1, 4), (2, 4)])
        self.assertEqual(shared["n"], 8)
        pair = shared["rows"][1]["sets"][0]
        self.assertEqual(pair["signs"], {"num_edges": (4, 0), "pagerank (mean)": (0, 4)})
        self.assertEqual(pair["settings"], [("a", model) for model in MODELS])
        text = str(figures.shared_sets_table(shared))
        self.assertIn("4 of 8", text); self.assertIn("a: 14m, 160m, 1b, 12b", text)
        self.assertIn("No coefficient", str(figures.shared_sets_table({"n": 0, "rows": []})))

    def test_leadlag_rows_follow_the_coefficient_order(self):
        from nnets_transformer.dashboard import figures
        def cell(value):
            return [{"mean": value, "sd": .1, "n": 3, "band": .1}]
        metrics = ["num_edges", "density", "pagerank (mean)"]
        # num_edges is undefined in the first panel, so first appearance would put it last.
        overview = {"lags": [0], "metrics": metrics, "panels": [
            ("a", {"num_edges": [{"mean": float("nan"), "sd": float("nan"), "n": 0, "band": float("nan")}],
                   "density": cell(.5), "pagerank (mean)": cell(.4)}),
            ("all tasks", {name: cell(.5) for name in metrics})]}
        order = ["pagerank (mean)", "num_edges"]  # density has no coefficient: last
        figure = figures.leadlag_dots(overview, "t", order=order)
        self.assertEqual(list(figure.layout.yaxis.categoryarray)[::-1], ["Mean PageRank", "Number of edges", "Edge density"])
        self.assertTrue(all(axis.zeroline and axis.zerolinewidth >= 3 for axis in figure.select_xaxes()))

    def test_sds_of_other_averaged_plots(self):
        import numpy as np
        from nnets_transformer.dashboard import figures, rq
        self.assertAlmostEqual(rq._nan_summary([.1, .3, float("nan")], [.2, .2, .2])["sd"], .2 / 2 ** .5)
        trends = {"metrics": ["num_edges"], "tasks": ["a"], "series": {("num_edges", "a"): [
            {"model": MODELS[0], "steps": [0, 1, 2, 4], "values": np.array([9, 1, 2, 3.])},
            {"model": MODELS[1], "steps": [0, 1, 2], "values": np.array([9, 3, 2.])}]}}
        mean = next(t for t in figures.topology_trend_grid(trends).data if t.name == "mean over sizes ± SD")
        self.assertEqual((list(mean.x), list(mean.y)), ([1, 2], [2, 2]))  # shared checkpoints only
        self.assertAlmostEqual(mean.customdata[0], 2 ** .5)
        cells = {("a", MODELS[0]): {"early": .5, "late": .1, "early_sd": .2, "late_sd": .05, "median": .3, "n": 9}}
        churn = figures.rq2_churn_summary({"cells": cells, "tasks": ["a"], "models": MODELS[:1]})
        self.assertEqual(churn.data[0].text[0][0], "0.50→0.10<br>±0.20 ±0.05")
        nan = float("nan")
        cells["a", MODELS[0]].update(early_sd=nan, late_sd=nan)
        churn = figures.rq2_churn_summary({"cells": cells, "tasks": ["a"], "models": MODELS[:1]})
        self.assertEqual(churn.data[0].text[0][0], "0.50→0.10")
        moves = figures.metric_comovement_heatmap({"metrics": ["x", "y"], "matrix": [[nan, nan], [.4, nan]],
                                                   "sd": [[nan, nan], [.1, nan]]})
        self.assertEqual(moves.data[0].text[1][0], "0.40<br>±0.10")
        lobes = figures._leadlag_lobes([.1, .5], [False, True], [0, 1], [.2, .3])
        self.assertEqual(lobes[0]["peak_sd"], .3)

    def test_trajectories_have_distinct_colors_and_sd_only_over_sizes(self):
        import numpy as np
        from nnets_transformer.dashboard import figures
        models = [f"EleutherAI/pythia-{n}m" for n in range(10, 20)]
        steps = [0, *(2 ** i for i in range(12))]
        trends = {"metrics": ["betweenness (median)"], "tasks": ["a"], "series": {("betweenness (median)", "a"): [
            {"model": m, "steps": steps, "values": np.arange(13.) * i} for i, m in enumerate(models)]}}
        for dark in (False, True):
            figure = figures.topology_trend_grid(trends, dark=dark)
            lines = {t.name: t for t in figure.data}
            self.assertEqual(len({lines[figures._size_label(m)].line.color for m in models}), 10)
            self.assertIn("median over sizes", lines)
            self.assertEqual(sum(t.fill == "toself" for t in figure.data), 1)  # the SD over sizes
            # One size: nothing varies, so no median and no SD.
            single = {**trends, "series": {key: entries[:1] for key, entries in trends["series"].items()}}
            self.assertEqual(len(figures.topology_trend_grid(single, dark=dark).data), 1)

    def test_mean_and_median_share_a_plot_or_not(self):
        import numpy as np
        from nnets_transformer.dashboard import figures
        def trends(metrics):
            return {"metrics": metrics, "tasks": ["a"], "series": {(name, "a"): [
                {"model": m, "steps": [1, 2, 3], "values": np.arange(3.) + i} for i, m in enumerate(MODELS[:2])]
                for name in metrics}}
        def titles(figure):
            return [note.text for note in figure.layout.annotations if note.text != "a"]
        def sizes(figure, axis):
            return [t.line.dash for t in figure.data if t.yaxis == axis and t.legendgroup in MODELS]
        rq1 = trends(["num_edges", "betweenness (mean)", "betweenness (median)", "pagerank (median)"])
        self.assertEqual(titles(figures.topology_trend_grid(rq1)), rq1["metrics"])
        together = figures.topology_trend_grid(rq1, stats="together")
        self.assertEqual(titles(together), ["num_edges", "betweenness", "pagerank (median)"])
        self.assertEqual(sizes(together, "y2"), ["solid", "solid", "dash", "dash"])
        self.assertEqual(sizes(together, "y3"), ["dash", "dash"])  # no mean to pair it with
        self.assertEqual([t.line.dash for t in together.data if t.yaxis == "y2" and t.name == "mean over sizes ± SD"],
                         ["solid", "dash"])
        # The mean out-strength is not a metric of its own (it equals the mean in-strength).
        strengths = trends(["in_strength (mean)", "in_strength (median)", "out_strength (median)"])
        strengths = figures.topology_trend_grid(strengths, stats="together")
        self.assertEqual(titles(strengths), ["in_strength", "out_strength"])
        self.assertEqual(sizes(strengths, "y2"), ["solid", "solid", "dash", "dash"])
        rq2 = trends(["pagerank"])
        for build in (figures.churn_trend_grid, figures.hub_persistence_grid):
            same, apart = build(rq2), build(rq2, stats="separate")
            self.assertEqual(titles(same), ["pagerank"])
            self.assertEqual(next(t for t in same.data if t.name == "median over sizes").line.dash, "dash")
            self.assertEqual(titles(apart), ["pagerank · mean over sizes", "pagerank · median over sizes"])
            self.assertEqual([t.yaxis for t in apart.data if t.name == "mean over sizes ± SD"], ["y"])
            self.assertEqual([t.yaxis for t in apart.data if t.name == "median over sizes"], ["y2"])
        for figure in (together, same, apart):  # one legend entry per name
            shown = [t.name for t in figure.data if t.showlegend is not False]
            self.assertEqual(len(shown), len(set(shown)))

    def test_titles_wrap_to_their_panel(self):
        from dash import dcc, html
        from plotly.subplots import make_subplots
        from nnets_transformer.dashboard import figures
        figure = make_subplots(rows=4, cols=1, row_titles=["closeness_out (median)"] * 4)
        long = "turnover of the hub set (1 minus Jaccard to the previous checkpoint)"
        figure.update_yaxes(title_text=long, row=1, col=1)
        figure.update_layout(height=480, margin=dict(t=40, b=40, r=20), legend=dict(orientation="h", y=-.01))
        figures.fit_all_titles((None, html.Div([dcc.Graph(figure=figure)])))
        self.assertIn("<br>", figure.layout.yaxis.title.text)
        self.assertEqual(figure.layout.yaxis.title.text.replace("<br>", " "), long)
        self.assertTrue(figure.layout.yaxis.automargin)
        self.assertEqual(figure.layout.annotations[0].text, "closeness_out<br>(median)")
        self.assertGreater(figure.layout.margin.r, 20)
        self.assertLess(figure.layout.legend.y, -.05)
        before = figure.to_json()
        self.assertEqual(figures.fit_titles(figure).to_json(), before)

    def test_every_task_line_and_point_has_a_threshold_sd(self):
        from nnets_transformer.dashboard import figures, rq
        fits = [{"task": task, "model": model, "threshold": t, "replacement": r, "score": "margin", "method": "ar1",
                 "adj_r2": value} for task in "ab" for model in MODELS
                for r, values in (("zero", (.1, .3, float("nan"))), ("mean", (0, 1, 1)))
                for t, value in zip((.1, .5, .9), values)]
        spread = figures.threshold_spread(fits, "margin", "ar1", "zero")
        self.assertEqual(len(spread), 8)
        self.assertAlmostEqual(spread["a", MODELS[0]], .2 / 2 ** .5)  # other ablation and undefined fit excluded
        figure = figures.rq1_fit_quality(rq.fit_quality(_regression()), spread)
        bands = [t for t in figure.data if t.fill == "toself" and t.legendgroup in ("a", "b")]
        self.assertEqual([len(t.x) for t in bands], [9, 9])  # four sizes there and back, and a gap
        points = [t for t in figure.data if t.error_y.array is not None]
        self.assertEqual(len(points), 2)
        self.assertTrue(all(math.isfinite(sd) for t in points for sd in t.error_y.array))

    def test_fit_factors_have_sd_mean_line_and_distinct_ablations(self):
        from nnets_transformer.dashboard import figures, rq
        ablations = ["donor/noising/matched", "donor/denoising/matched", "zero/noising"]
        fits = [{"task": task, "model": model, "threshold": t, "replacement": r, "score": "margin",
                 "method": "ar1", "adj_r2": base + .2 * i, "n": 50, "live": 1.0}
                for task, base in (("a", .1), ("b", .5)) for i, model in enumerate(MODELS[:2])
                for t in (.1, .5) for r in ablations]
        summaries = rq.fit_vs_factors(fits, "margin", "ar1", .5, "zero/noising")
        ablation = summaries["replacement"]
        self.assertAlmostEqual(ablation["by_task"]["a"][0], .2)
        self.assertAlmostEqual(ablation["sd"]["a"][0], .2 / 2 ** .5)  # over sizes
        self.assertAlmostEqual(ablation["mean"][0], .4)
        self.assertAlmostEqual(ablation["mean_sd"][0], .4 / 2 ** .5)  # over task means
        self.assertEqual(len({figures.ablation_label(r) for r in ablations}), 3)
        figure = figures.fit_factor_grid(summaries, dark=True)
        self.assertEqual(sum(t.name == figures.MEAN_NAME for t in figure.data), 3)  # all but "vs task"
        self.assertTrue(all(axis.range is None and axis.matches is None for axis in figure.select_yaxes()))
        boxes = [t for t in figure.data if t.type == "box"]
        self.assertEqual(len(boxes), 6)  # two tasks in each of vs ablation, vs task, vs score
        self.assertTrue(all(t.boxmean == "sd" for t in boxes))
        self.assertEqual((list(boxes[0].x), len(boxes[0].y)), ([0, 0, 1, 1, 2, 2], 6))  # one value per size

    def test_supported_configurations_need_checkpoints_in_every_setting(self):
        from nnets_transformer.dashboard import figures, rq

        def fits(threshold, r2, n, score="margin", tasks=("a", "b"), method="ar1"):
            return [{"task": task, "model": model, "threshold": threshold, "replacement": "zero/noising",
                     "score": score, "method": method, "adj_r2": r2, "n": n, "live": 1.0}
                    for task in tasks for model in MODELS[:2]]
        records = fits(.1, .4, 150) + fits(.2, .6, 120) + fits(.3, .9, 150) + fits(.4, .95, 150)
        records[8]["n"] = 4                        # threshold .3: one fit on too few checkpoints
        records[12]["adj_r2"] = float("nan")       # threshold .4: one undefined fit
        records += fits(.5, .99, 150, score="accuracy", tasks=("a",)) + fits(.6, .99, 150, method="none")
        best = rq.supported_configurations(records, "ar1", 100)
        self.assertEqual([row["threshold"] for row in best["rows"]], [.2, .1])
        self.assertEqual((best["n_settings"], best["tried"], best["partial_scores"]), (4, 5, ["accuracy"]))
        self.assertEqual((best["rows"][0]["min_n"], sorted(best["rows"][0]["tasks"])), (120, ["a", "b"]))
        self.assertEqual(rq.supported_configurations(records, "ar1", 0)["rows"][0]["threshold"], .3)
        text = str(figures.best_settings_table(best, {"margin": "margin"}, dark=True))
        self.assertIn("at least 120 checkpoints", text)
        empty = rq.supported_configurations(records, "ar1", 1000)
        self.assertIn("lower minimum", str(figures.best_settings_table(empty)))
        self.assertEqual(rq.supported_configurations([], "ar1")["rows"], [])

    def test_radar_ranks_by_area_and_encodes_the_setting(self):
        from nnets_transformer.dashboard import figures, rq
        rows = [{"replacement": ("zero/noising", "donor/noising/resample")[i % 2], "threshold": i / 10, "score": "margin",
                 "mean": .1 * i, "weak": .05 * i, "shift": None if i == 0 else .1 - .01 * i,
                 "min_n": 100 + i, "tasks": {"a": .1 * i, "b": .7 - .1 * i}} for i in range(7)]
        profiles = rq.radar_profiles({"rows": rows, "tasks": ["a", "b"]})
        self.assertEqual([a["name"] for a in profiles["axes"]],
                         ["R² a", "R² b", "weak-fit R²", "threshold stability (ΔR²)", "fewest checkpoints"])
        best, last = profiles["rows"][0], next(r for r in profiles["rows"] if r["threshold"] == 0)
        self.assertEqual(best["threshold"], .6)
        for got, expected in zip(best["radii"], [1, rq.RADAR_FLOOR, 1, 1, 1]):  # smallest shift is outermost
            self.assertAlmostEqual(got, expected)
        self.assertAlmostEqual(best["area"], (3 + 2 * rq.RADAR_FLOOR) / 5)
        self.assertAlmostEqual(last["radii"][3], rq.RADAR_FLOOR)  # no neighbouring threshold
        for dark in (False, True):
            for split in (False, True):
                figure = figures.best_settings_radar(profiles, top=5, split=split, dark=dark)
                outlines = [t for t in figure.data if t.r[0] is not None]
                self.assertEqual(len(outlines), 7)
                self.assertEqual(len({t.line.color for t in outlines}), 7)  # one colour per threshold
                self.assertEqual({(t.line.dash, t.marker.symbol) for t in outlines},
                                 {("solid", "diamond-open"), ("dashdot", "diamond-open")})
                self.assertEqual([t.line.color.endswith(",1)") for t in outlines], [False] * 2 + [True] * 5)
                self.assertEqual(len({t.subplot for t in outlines}), 2 if split else 1)
                self.assertTrue(all((t.subplot == "polar2") == (split and t.line.dash == "dashdot") for t in outlines))
        few = figures.best_settings_radar(rq.radar_profiles({"rows": rows[:2], "tasks": ["a", "b"]}))
        self.assertEqual(sum(t.r[0] is not None for t in few.data), 2)
        self.assertEqual(len(set(figures._REPLACEMENT_DASHES.values())), 6)  # no two replacements look alike
        self.assertEqual(rq.radar_profiles({"rows": [], "tasks": []})["rows"], [])
        figures.best_settings_radar({"axes": [], "rows": []}, dark=True)

    def test_configuration_shift_is_the_larger_neighbouring_change(self):
        from nnets_transformer.dashboard import rq
        fits = [{"task": "a", "model": model, "threshold": t, "replacement": "zero/noising", "score": "margin",
                 "method": "ar1", "adj_r2": r2, "n": n, "live": 1.0}
                for t, r2, n in ((.1, .1, 150), (.2, .4, 150), (.3, .5, 20)) for model in MODELS[:2]]
        rows = {row["threshold"]: row for row in rq.supported_configurations(fits, "ar1", 100)["rows"]}
        self.assertAlmostEqual(rows[.2]["shift"], .3)
        self.assertAlmostEqual(rows[.2]["weak"], .4)

    def test_best_configuration_uses_the_same_settings_everywhere(self):
        from unittest import mock
        from nnets_transformer.dashboard import figures, rq
        nan = float("nan")
        def fits(repository, replacement, scores, methods):
            # "sparse" fits one setting very well and is undefined in the other; "full" fits both fairly.
            values = {"sparse": (.9, nan), "full": (.5, .6)}[replacement]
            return [{"task": task, "model": MODELS[0], "replacement": replacement, "threshold": t, "score": "normp",
                     "method": m, "adj_r2": v - (t == .1) * .1} for m in methods for t in (.1, .5)
                    for task, v in zip("ab", values)]
        with mock.patch.object(rq, "threshold_fits", fits), \
                mock.patch.object(rq, "latest_full_exports", return_value=mock.Mock(export_id=["e"])), \
                mock.patch.object(rq, "_replacements", return_value={"sparse": 1, "full": 2}):
            best = rq.best_configurations(None, ("normp",))
        self.assertEqual(set(best), set(rq.PREWHITEN_METHODS))
        self.assertEqual((best["ar1"]["replacement"], best["ar1"]["threshold"]), ("full", .5))
        self.assertAlmostEqual(best["ar1"]["mean"], .55)
        self.assertEqual(best["ar1"]["fitted"], 2)
        self.assertIn("replacement full · threshold 0.5 · score P(correct)",
                      str(figures.rq1_best_configurations(best, {"normp": "P(correct)"})))
        self.assertIsNone(rq.best_threshold([]))

    def test_coefficient_distributions_pool_every_kept_coefficient(self):
        from nnets_transformer.dashboard import figures, rq
        import numpy as np
        regression = _regression()
        pooled = rq.setting_coefficients(regression, .5, "zero")
        self.assertEqual((pooled["n_fits"], pooled["n_settings"]), (8, 8))  # constant-score setting has no fit
        self.assertEqual(sorted(pooled["coefs"]["num_edges"]), [.1] * 4 + [.5] * 4)
        self.assertEqual(list(pooled["coefs"]["density"]), [.2] * 4)  # aliased in task a: not counted
        self.assertEqual({task for task, _ in pooled["settings"]["density"]}, {"b"})
        figure = figures.coefficient_distributions(pooled, "t")
        self.assertEqual(list(figure.layout.yaxis.ticktext)[::-1],
                         [figures.predictor_alias(name) for name in pooled["coefs"]])
        traces = {trace.name: trace for trace in figure.data}
        self.assertEqual(set(traces), {"all coefficients", "significant (|t| > 2)", "summary"})
        rows = {row[1]: list(row) for row in traces["summary"].customdata}
        # Four significant fits each: num_edges (mean |coef| .3, tied with pagerank, canonical order) first;
        # never significant: pagerank (median) (.225) before density (.2).
        self.assertEqual(list(pooled["coefs"]), ["num_edges", "pagerank (mean)", "pagerank (median)", "density"])
        # num_edges: .5 with t = 3 in the four task-a fits, .1 with t = 1 in the four task-b fits.
        self.assertEqual(rows["num_edges"][2:], ["+0.30", "0.21", "+0.30", "100%", "8", "+0.50", "0.00", "+0.50", "100%",
                                                 "4", 4, 0, 4, 8])
        self.assertEqual(rows["density"][7:12], ["–", "–", "–", "–", "0"])  # never significant
        self.assertIn("<b>4 of 8</b> (50%)", [note.text for note in figure.layout.annotations])
        for name in ("all coefficients", "significant (|t| > 2)"):  # each curve has its own peak height
            self.assertAlmostEqual(max(y for y in traces[name].y[:403]), 3.8)  # num_edges: top row, y = 3
        grid = np.linspace(-1, 1, 401)
        values = np.array([-.2, -.1, 0, .1, .2, 5.0])
        self.assertAlmostEqual(figures._densities(values, values[:1], grid)[1].max(), 1)
        self.assertEqual(figures._densities(values, values[5:], grid)[1].max(), 0)  # off the axis: not drawn
        self.assertEqual(figures._densities(values, values[:0], grid)[1].max(), 0)
        # An extreme fit is off the axis but still in the mean, and the dark theme builds.
        regression["cells"][("b", MODELS[0])]["coef"]["num_edges"] = 1e6
        extreme = rq.setting_coefficients(regression, .5, "zero")
        figure = figures.coefficient_distributions(extreme, "t", dark=True)
        row = next(r for t in figure.data if t.name == "summary" for r in t.customdata if r[1] == "num_edges")
        self.assertGreater(float(row[2]), 1e5)
        nothing = {"cells": {("c", MODELS[0]): regression["cells"][("c", MODELS[0])]}}
        empty = rq.setting_coefficients(nothing, .5, "zero")
        self.assertEqual(len(figures.coefficient_distributions(empty, "t").data), 0)

    def test_predictor_aliases_are_readable_and_distinct(self):
        from nnets_transformer.dashboard import figures, rq
        self.assertEqual(figures.predictor_alias("closeness_in (mean)"), "Mean in-closeness")
        self.assertEqual(figures.predictor_alias("hub churn: pagerank"), "Hub turnover (PageRank)")
        self.assertEqual(figures.predictor_alias("hub comp: in_strength/attn.q"),
                         "Hub share: attention queries (in-strength)")
        self.assertEqual(figures.predictor_alias("something_new"), "something_new")
        names = [*rq.GRAPH_FEATURES, *rq.HUB_CHURN_NAMES,
                 *(f"{m} ({s})" for m in rq.CENTRALITY_METRICS for s in rq.CENTRALITY_STATS),
                 *(rq.hub_comp_name(m, site) for m in rq.CENTRALITY_METRICS for site in figures._SITE_ALIASES)]
        self.assertEqual(len({figures.predictor_alias(name) for name in names}), len(names))

    def test_threshold_lines_share_task_colour(self):
        from nnets_transformer.dashboard import figures, rq
        points = [{"task": task, "model": model, "threshold": t, "adj_r2": .1 * i + t, "n": 50, "live": 1.0}
                  for task in ("a", "b") for i, model in enumerate(MODELS) for t in (.1, .5, .9)]
        figure = figures.rq1_threshold_fit(points, "ar1", rq.best_threshold(points))
        self.assertEqual(len(figure.data), 8)  # one line per task x size
        self.assertEqual(figure.layout.shapes[0].x0, .9)  # the line marks the best mean threshold
        self.assertIn("AR(1)", figure.layout.title.text)
        colors, styles = {}, {}
        for trace in figure.data:
            self.assertEqual(list(trace.x), [.1, .5, .9])
            colors.setdefault(trace.legendgroup, set()).add(trace.line.color)
            styles.setdefault(trace.name, set()).add((trace.marker.symbol, trace.line.dash))
        self.assertTrue(all(len(c) == 1 for c in colors.values()))
        self.assertNotEqual(colors["a"], colors["b"])
        self.assertTrue(all(len(s) == 1 for s in styles.values()))  # a size looks the same in every task
        self.assertEqual(len(set.union(*styles.values())), 4)
        self.assertEqual(len(figures.rq1_threshold_fit([]).data), 0)

    def test_pairs_keep_the_selected_setting(self):
        from unittest import mock
        import numpy as np
        import pandas as pd
        from nnets_transformer.dashboard import figures, rq
        frame = pd.DataFrame([{"export_id": f"{task}|{model}", "task": task, "model": model}
                              for task in ("sva", "ioi", "induction") for model in MODELS[::-1]])
        repository = mock.Mock()
        repository.identify.return_value = (None, MODELS[1], "ioi")
        repository.trajectories.return_value = pd.DataFrame([{"trajectory_id": "t", "replacement": "zero"}])
        def columns(repository, export_id, *args):
            rng = np.random.default_rng(sum(map(ord, export_id)))
            return {"steps": list(range(40)), "columns": {"density": rng.normal(size=40), "num_edges": np.ones(40)}}
        with mock.patch.object(rq, "latest_full_exports", return_value=frame), \
                mock.patch.object(rq, "_representative_trajectory", return_value="t"), \
                mock.patch.object(rq, "_setting_columns", columns), \
                mock.patch.object(rq, "_hub_series", return_value={}):
            for axis, expected, own in (("task", ["induction", "ioi", "sva"], "ioi"), ("model", MODELS, MODELS[1])):
                pairs = rq.cross_setting(repository, f"ioi|{MODELS[1]}", "t", .5, axis)
                self.assertEqual((pairs["cols"], pairs["selected"]), (expected, own))  # in canonical order
                values = dict(zip(pairs["rows"], pairs["matrix"]))
                self.assertAlmostEqual(values["density"][expected.index(own)], 1.0)
                self.assertTrue(math.isnan(values["num_edges"][expected.index(own)]))  # constant: undefined
                figure = figures.rq1_pairs(pairs["matrix"], pairs["rows"], pairs["cols"], pairs["band"], "", own)
                self.assertEqual([x for x in figure.data[0].x if "(selected)" in x], [f"{own} (selected)"])

    def test_aggregate_pairs_use_every_pair_and_no_reference(self):
        from unittest import mock
        import numpy as np
        import pandas as pd
        from nnets_transformer.dashboard import figures, rq
        tasks = ("sva", "ioi", "induction")
        frame = pd.DataFrame([{"export_id": f"{task}|{model}", "task": task, "model": model}
                              for task in tasks for model in MODELS[::-1]])
        noise = {task: np.random.default_rng(i).normal(size=41) for i, task in enumerate(tasks)}
        def columns(repository, export_id, *args):
            task, model = export_id.split("|")
            # Same path at every size of a task, except that the smallest model is mirrored and lacks step 0.
            sign, start = (-1, 1) if model == MODELS[0] else (1, 0)
            edges = sign * noise[task][start:]
            return {"steps": list(range(start, 41)),
                    "columns": {"num_edges": edges, "density": edges / 7, "active_nodes": np.ones(41 - start)}}
        with mock.patch.object(rq, "latest_full_exports", return_value=frame), \
                mock.patch.object(rq, "_representative_trajectory", return_value="t"), \
                mock.patch.object(rq, "_setting_columns", columns), \
                mock.patch.object(rq, "_hub_series", return_value={}):
            sizes = rq.cross_setting_all(None, .5, "zero", "model", "none")
            across = rq.cross_setting_all(None, .5, "zero", "task", "none")
        self.assertEqual(sizes["cols"], ["induction", "ioi", "sva", "all"])
        self.assertEqual(across["cols"], [*MODELS, "all"])
        self.assertEqual(sizes["rows"], ["num_edges"])  # density duplicates it, active_nodes is constant
        cell = sizes["cells"]["num_edges", "ioi"]
        # 6 pairs of 4 sizes: 3 agree (r = 1) and 3 involve the mirrored one (r = -1).
        self.assertEqual((cell["n"], cell["share"]), (6, 1.0))
        self.assertAlmostEqual(cell["mean"], 0.0)
        self.assertAlmostEqual(cell["low"], -1.0); self.assertAlmostEqual(cell["high"], 1.0)
        self.assertEqual(sizes["cells"]["num_edges", "all"]["n"], 18)
        self.assertEqual(across["cells"]["num_edges", "all"]["n"], 12)  # 3 task pairs x 4 sizes
        for data, axis in ((sizes, "model"), (across, "task")):
            figure = figures.rq1_pairs_all(data, axis, dark=True)
            self.assertEqual(figure.data[0].x[-1], "all")
        self.assertEqual(len(figures.rq1_pairs_all({"rows": [], "cols": [], "cells": {}}, "task").data), 0)

    def test_metric_correlations_cover_hub_metrics_and_align_gaps(self):
        from unittest import mock
        import numpy as np
        import pandas as pd
        from nnets_transformer.dashboard import figures, rq
        frame = pd.DataFrame([{"export_id": task, "task": task, "model": MODELS[0]} for task in ("ioi", "sva")])
        path = np.random.default_rng(0).normal(size=30)
        churn, share = rq.hub_churn_name("pagerank"), rq.hub_comp_name("pagerank", "attn.q")
        def hub(repository, export_id, *args):
            # The same path in both tasks, undefined at different checkpoints.
            gap = 5 if export_id == "ioi" else 12
            return {churn: pd.Series(path).drop([0, gap]), share: pd.Series(-path)}
        with mock.patch.object(rq, "latest_full_exports", return_value=frame), \
                mock.patch.object(rq, "_representative_trajectory", return_value="t"), \
                mock.patch.object(rq, "_hub_series", hub), \
                mock.patch.object(rq, "_setting_columns", lambda *args: {
                    "steps": list(range(30)), "columns": {"num_edges": path, "active_nodes": np.ones(30)}}):
            settings = rq.metric_settings(None, .5, "zero")
            for method in ("none", "difference", "ar1"):
                pairs = rq.cross_setting_all(None, .5, "zero", "task", method)
                self.assertEqual(pairs["rows"], ["num_edges", churn, share])
                for name in pairs["rows"]:
                    self.assertAlmostEqual(pairs["cells"][name, "all"]["mean"], 1.0)
                moves = rq.metric_comovement(None, .5, "zero", method, "all", settings=settings)
                self.assertEqual(moves["metrics"], ["num_edges", churn, share])  # the constant one is left out
                self.assertAlmostEqual(moves["matrix"][1][0], 1.0)
                self.assertAlmostEqual(moves["matrix"][2][1], -1.0)
                self.assertTrue(math.isnan(moves["matrix"][0][1]))  # lower triangle only
                self.assertEqual((moves["n"][1][0], moves["sd"][1][0] < 1e-9), (2, True))
        self.assertIn("Hub turnover (PageRank)", figures.metric_comovement_heatmap(moves).data[0].y)
        # The matrix equals the pairwise correlations, whatever the gaps.
        rng = np.random.default_rng(1)
        columns = {name: rng.normal(size=40).cumsum() for name in ("num_edges", "active_nodes", churn, share)}
        columns[churn][[0, 7, 8]] = columns[share][[0, 20]] = np.nan
        names, matrix = rq._comovement_matrix(columns, "ar1")
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                self.assertAlmostEqual(matrix[i, j], rq._paired_correlation(columns[a], columns[b], "ar1")["lag0"])

    def test_lag_overview_averages_settings_and_drops_duplicates(self):
        from nnets_transformer.dashboard import figures, rq
        nan = float("nan")
        def entry(model, metric, values):
            return {"model": model, "metric": metric, "values": values, "band": .3}
        per_task = {"ioi": [entry(MODELS[0], "num_edges", [.1, .5, nan]), entry(MODELS[1], "num_edges", [.3, -.5, nan]),
                            entry(MODELS[0], "density", [.1, .5, nan]), entry(MODELS[0], "active_nodes", [nan] * 3)],
                    "sva": [entry(MODELS[0], "num_edges", [.2, .6, .4])]}
        crosscorr = {"tasks": ["ioi", "sva"], "lags": [-1, 0, 1], "per_task": per_task}
        overview = rq.lag_overview(crosscorr)
        self.assertEqual(overview["metrics"], ["num_edges"])
        self.assertEqual([title for title, _ in overview["panels"]], ["ioi", "sva", "all tasks"])
        first, middle, last = overview["panels"][0][1]["num_edges"]
        self.assertAlmostEqual(first["mean"], .2); self.assertEqual(first["share"], 0.0)
        self.assertAlmostEqual(middle["mean"], 0.0); self.assertEqual(middle["share"], 1.0)  # signs disagree
        self.assertEqual(last["n"], 0)
        pooled = overview["panels"][2][1]["num_edges"]
        self.assertEqual([c["n"] for c in pooled], [3, 3, 1])
        self.assertAlmostEqual(pooled[0]["mean"], .2)  # every setting weighs the same
        figure = figures.rq1_lag_overview(overview, dark=True)
        self.assertEqual(len(figure.data), 3)
        self.assertEqual(figure.data[0].text[0][1], figures.STAR)
        detail = figures.rq1_lag_metric(crosscorr, "num_edges")
        self.assertEqual([list(t.y) for t in detail.data], [["14m", "160m"], ["14m"]])
        self.assertEqual(len(figures.rq1_lag_metric(crosscorr, "active_nodes").data), 0)
        self.assertNotIn("density", rq.LAG_METRICS); self.assertIn("closeness_out (mean)", rq.LAG_METRICS)


if __name__ == "__main__":
    unittest.main()
