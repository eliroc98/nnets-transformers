"""RQ2 lag-0 tables and joint-regression equations on synthetic data (no exports, no torch)."""
import unittest

import numpy as np

try:
    import dash  # noqa: F401
    HAVE_DASH = True
except ImportError:
    HAVE_DASH = False

MODELS = ["EleutherAI/pythia-14m", "EleutherAI/pythia-160m"]
METRICS = ["betweenness", "pagerank"]


def _cc(lag0, band=.2, status="ok"):
    return {"lag0": lag0, "band": band, "status": status, "peak_lag": 1, "peak_value": lag0}


def _grid():
    nan = float("nan")
    cells = {
        ("a", MODELS[0], "betweenness"): _cc(.5),
        ("a", MODELS[0], "pagerank"): _cc(0.0, status="constant"),   # frozen churn: undefined, not 0
        ("a", MODELS[1], "betweenness"): _cc(-.4),
        ("a", MODELS[1], "pagerank"): _cc(.1),
        ("b", MODELS[0], "betweenness"): _cc(0.0, status="constant score"),
        ("b", MODELS[0], "pagerank"): _cc(0.0, status="constant score"),
    }
    fit = {"coef": {"betweenness": .6, "pagerank": nan}, "t": {"betweenness": 3.0, "pagerank": nan},
           "status": {"betweenness": "kept", "pagerank": "constant"}, "adj_r2": .3, "n": 20, "rank": 1}
    flat = {"coef": {m: nan for m in METRICS}, "t": {m: nan for m in METRICS},
            "status": {m: "degenerate" for m in METRICS}, "adj_r2": nan, "n": 20, "rank": 0}
    frozen = {**flat, "status": {m: "constant" for m in METRICS}}  # score varies, every churn constant
    regression = {"cells": {("a", MODELS[0]): fit, ("b", MODELS[0]): flat, ("a", MODELS[1]): frozen},
                  "models": MODELS,
                  "tasks": ["a", "b"], "predictors": METRICS, "n_settings": 2}
    return {"cells": cells, "metrics": METRICS, "models": MODELS, "tasks": ["a", "b"],
            "regression": regression}


class ConstantSeries(unittest.TestCase):
    def test_is_constant(self):
        from nnets_transformer.analysis import timeseries as ts
        self.assertTrue(ts.is_constant(np.full(10, 3.0)))
        self.assertTrue(ts.is_constant(np.arange(10.0)))  # constant first difference
        self.assertFalse(ts.is_constant(np.arange(10.0), "none"))
        self.assertFalse(ts.is_constant(np.array([0, 1, 0, 2, 1, 3, 2, 5.0])))
        varying = np.array([0, 1, 0, 2, 1, 3, 2, 5.0])
        fit = ts.standardized_ols(varying, {"x": np.full(8, 1.0)})
        self.assertEqual(fit["status"], ["constant"])  # not "degenerate": the score itself varies

    def test_cross_correlation_short_series(self):
        from nnets_transformer.analysis import timeseries as ts
        # 5 checkpoints -> 4 differenced points, fewer than max_lag: out-of-range lags are NaN, not a crash.
        out = ts.cross_correlation(np.array([0, 2, 1, 4, 3.0]), np.array([.84, .92, .9, .85, .92]), 5)
        self.assertEqual(len(out["values"]), 11)
        self.assertTrue(np.isnan(out["values"][0]) and np.isnan(out["values"][-1]))
        self.assertFalse(np.isnan(out["lag0"]))
        self.assertTrue(np.isfinite(out["peak_value"]))


@unittest.skipUnless(HAVE_DASH, "dashboard extras not installed")
class RQ2Tables(unittest.TestCase):
    def test_table_markers_and_header_counts(self):
        from nnets_transformer.dashboard import figures
        text = str(figures.rq2_turnover_table(_grid()))
        # tot = 2: settings (a,14m), (a,160m); (b,14m) has a constant score and is excluded.
        self.assertIn("' (2/2 · '", text); self.assertIn("'+1'", text); self.assertIn("'−1'", text)  # betweenness: |0.5| and |-0.4| beyond the 0.2 band
        self.assertIn("' (0/2 · '", text)  # pagerank: constant in one, 0.1 inside the band
        self.assertIn("1 with a constant score excluded", text)
        self.assertIn("correlation undefined, not 0", text)        # "×" cell
        self.assertIn("constant behavioral score", text)           # "—" cell
        self.assertIn("no data for this setting", text)            # (b, 160m) never ran
        self.assertIn("strongest at lag +1", text)                  # value tooltip
        self.assertNotIn("'0.00'", text)  # no undefined correlation rendered as a number
        self.assertIn("adjusted R²", text)
        self.assertIn("'0.30'", text)                               # (a, 14m) joint fit
        self.assertIn("every centrality metric series is constant", text)  # (a, 160m): all churn frozen

    def test_overall_turnover_column(self):
        from unittest import mock
        import pandas as pd
        from nnets_transformer.dashboard import figures, rq
        rng = np.random.default_rng(0)
        score, first, second = rng.normal(size=(3, 30))
        frame = pd.DataFrame([{"export_id": "e", "task": "a", "model": MODELS[0]}])
        features = pd.DataFrame({"step": range(30), "oriented_clean_score": score})
        repository = mock.Mock()
        repository.select.return_value = pd.concat(
            pd.DataFrame({"step": range(30), "metric": m, "churn": v}) for m, v in zip(METRICS, (first, second)))
        with mock.patch.object(rq, "latest_full_exports", return_value=frame), \
                mock.patch.object(rq, "_representative_trajectory", return_value="t"), \
                mock.patch.object(rq, "_features", return_value=features):
            grid = rq.grid_turnover(repository, .5, "zero/noising")
        self.assertEqual(grid["metrics"], [rq.OVERALL_TURNOVER, *METRICS])
        expected = np.corrcoef(np.diff((first + second) / 2), np.diff(score))[0, 1]
        self.assertAlmostEqual(grid["cells"][("a", MODELS[0], rq.OVERALL_TURNOVER)]["lag0"], expected)
        self.assertEqual(grid["regression"]["predictors"], METRICS)  # the mean is not a regressor
        self.assertEqual({e["metric"] for e in grid["crosscorr"]["per_task"]["a"]}, set(METRICS))
        self.assertIn("hub turnover · mean over centralities", str(figures.rq2_turnover_table(grid)))

    def test_equations(self):
        from nnets_transformer.dashboard import figures
        text = str(figures.rq2_equations(_grid(), "turnover"))
        self.assertIn("Δ score = ", text)
        self.assertIn("betweenness churn", text)
        self.assertIn("pagerank churn (constant)", text)  # left out, named in the tooltip
        self.assertIn("constant behavioral score", text)
        self.assertIn("every predictor is constant", text)
        composition = str(figures.rq2_equations(_grid(), "composition"))
        self.assertIn("betweenness share", composition)
        self.assertIn("No settings", str(figures.rq2_equations({"cells": {}}, "turnover")))


if __name__ == "__main__":
    unittest.main()
