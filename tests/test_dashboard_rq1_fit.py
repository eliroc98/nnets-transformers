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


if __name__ == "__main__":
    unittest.main()
