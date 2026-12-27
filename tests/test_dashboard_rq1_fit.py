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
        self.assertEqual(len(figure.data), 4)  # two tasks x two panels
        self.assertTrue(all(not math.isnan(y) for trace in figure.data for y in trace.y))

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
                mock.patch.object(rq, "_setting_columns", columns):
            for axis, expected, own in (("task", ["induction", "ioi", "sva"], "ioi"), ("model", MODELS, MODELS[1])):
                pairs = rq.cross_setting(repository, f"ioi|{MODELS[1]}", "t", .5, axis)
                self.assertEqual((pairs["cols"], pairs["selected"]), (expected, own))  # in canonical order
                values = dict(zip(pairs["rows"], pairs["matrix"]))
                self.assertAlmostEqual(values["density"][expected.index(own)], 1.0)
                self.assertTrue(math.isnan(values["num_edges"][expected.index(own)]))  # constant: undefined
                figure = figures.rq1_pairs(pairs["matrix"], pairs["rows"], pairs["cols"], pairs["band"], "", own)
                self.assertEqual([x for x in figure.data[0].x if "(selected)" in x], [f"{own} (selected)"])


if __name__ == "__main__":
    unittest.main()
