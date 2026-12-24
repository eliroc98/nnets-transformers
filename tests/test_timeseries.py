import unittest
import numpy as np
import pandas as pd

from nnets_transformer.analysis import timeseries as ts
from nnets_transformer.metrics.behavioral import orientation, oriented_score


class PrewhitenAndEffectiveN(unittest.TestCase):
    def test_difference_removes_linear_trend(self):
        trend = np.arange(20, dtype=float)
        self.assertTrue(np.allclose(ts.prewhiten(trend, "difference"), 1.0))

    def test_none_is_identity(self):
        x = np.array([3.0, 1.0, 4.0, 1.5])
        self.assertTrue(np.array_equal(ts.prewhiten(x, "none"), x))

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            ts.prewhiten([1.0, 2.0], "wavelet")

    def test_effective_n_below_raw_for_persistent_series(self):
        trend = np.arange(50, dtype=float)
        self.assertLess(ts.effective_n(trend), 50)

    def test_lag1_autocorr_near_one_for_trend(self):
        self.assertGreater(ts.lag1_autocorr(np.arange(40, dtype=float)), 0.9)


class CrossCorrelation(unittest.TestCase):
    def test_contemporaneous_series_peak_at_lag_zero(self):
        rng = np.random.default_rng(0)
        base = np.cumsum(rng.normal(size=120))
        out = ts.cross_correlation(base, base, max_lag=5)
        self.assertEqual(out["peak_lag"], 0)
        self.assertGreater(out["lag0"], out["band"])

    def test_detects_lead_lag(self):
        # y is x delayed by 2 steps -> x leads y -> positive peak lag.
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.normal(size=200))
        y = np.empty_like(x)
        y[2:], y[:2] = x[:-2], x[:2]
        out = ts.cross_correlation(x, y, max_lag=5)
        self.assertEqual(out["peak_lag"], 2)

    def test_unrelated_series_near_zero(self):
        rng = np.random.default_rng(2)
        a = np.cumsum(rng.normal(size=300))
        b = np.cumsum(rng.normal(size=300))
        out = ts.cross_correlation(a, b, max_lag=4)
        self.assertLess(abs(out["lag0"]), 0.3)


class Orientation(unittest.TestCase):
    def test_known_metrics_are_higher_better(self):
        for metric in ("target_log_probability", "logit_difference", "probability_group_difference"):
            self.assertEqual(orientation(metric), 1.0)

    def test_unknown_metric_raises(self):
        with self.assertRaises(ValueError):
            orientation("perplexity")

    def test_oriented_score_preserves_higher_better_and_original(self):
        frame = pd.DataFrame({"metric": ["logit_difference", "logit_difference"],
                              "clean_score": [1.0, -2.0]})
        out = oriented_score(frame)
        self.assertTrue(np.array_equal(out["oriented_score"], [1.0, -2.0]))
        self.assertIn("clean_score", out)  # non-destructive


class StandardizedOls(unittest.TestCase):
    def test_recovers_driver_and_ignores_noise(self):
        rng = np.random.default_rng(7)
        x1 = np.cumsum(rng.normal(size=200))            # the real driver (trending)
        x2 = np.cumsum(rng.normal(size=200))            # unrelated trending series
        y = np.cumsum(np.diff(x1, prepend=x1[0])) * 2 + rng.normal(0, 0.01, 200)
        out = ts.standardized_ols(y, {"x1": x1, "x2": x2})
        self.assertEqual(out["names"], ["x1", "x2"])
        self.assertGreater(abs(out["t"][0]), abs(out["t"][1]))   # x1 more significant than x2
        self.assertGreater(out["adj_r2"], 0.8)
        self.assertEqual(out["rank"], 2)                         # both independent -> both kept

    def test_aliased_column_dropped_without_blowup(self):
        rng = np.random.default_rng(5)
        x1 = np.cumsum(rng.normal(size=150))
        dup = x1.copy()                                          # exact duplicate -> aliased
        y = x1 * 3 + rng.normal(0, 0.01, 150)
        out = ts.standardized_ols(y, {"x1": x1, "dup": dup})
        self.assertEqual(out["rank"], 1)
        self.assertEqual(int(np.sum(~np.isnan(out["coef"]))), 1)  # exactly one of the pair kept
        self.assertLess(np.nanmax(np.abs(out["coef"])), 50)      # no rank-deficient mega-coefficients

    def test_constant_response_is_not_a_perfect_fit(self):
        x = np.cumsum(np.random.default_rng(6).normal(size=100))
        out = ts.standardized_ols(np.ones(100), {"x": x})
        self.assertTrue(np.isnan(out["adj_r2"]))                 # nothing to explain, not adj_R2 = 1
        self.assertTrue(np.all(np.isnan(out["coef"])))

    def test_constant_predictor_is_aliased(self):
        rng = np.random.default_rng(8)
        x = np.cumsum(rng.normal(size=120))
        y = x * 2 + rng.normal(0, 0.01, 120)
        out = ts.standardized_ols(y, {"x": x, "frozen": np.full(120, 2.0)})
        self.assertFalse(np.isnan(out["coef"][0]))              # x kept
        self.assertTrue(np.isnan(out["coef"][1]))               # constant predictor dropped

    def test_status_distinguishes_constant_from_aliased(self):
        rng = np.random.default_rng(9)
        x = np.cumsum(rng.normal(size=130))
        y = x * 2 + rng.normal(0, 0.01, 130)
        out = ts.standardized_ols(y, {"x": x, "dup": x.copy(), "frozen": np.full(130, 7.0)})
        status = dict(zip(out["names"], out["status"]))
        self.assertEqual(status["x"], "kept")
        self.assertEqual(status["dup"], "aliased")              # collinear with x
        self.assertEqual(status["frozen"], "constant")          # no variation


@unittest.skipUnless(__import__("importlib").util.find_spec("ruptures"), "ruptures not installed")
class ChangePoints(unittest.TestCase):
    def test_finds_single_break(self):
        signal = np.concatenate([np.zeros(30), np.ones(30) * 5])
        bkps = ts.change_points(signal, n_bkps=1)
        self.assertEqual(bkps[-1], 60)
        self.assertTrue(28 <= bkps[0] <= 32)


@unittest.skipUnless(__import__("importlib").util.find_spec("hmmlearn"), "hmmlearn not installed")
class HmmRegimes(unittest.TestCase):
    def test_returns_state_path_and_posteriors(self):
        rng = np.random.default_rng(3)
        signal = np.concatenate([rng.normal(0, 0.1, 40), rng.normal(0, 2.0, 40)])
        out = ts.hmm_regimes(signal, n_states=2)
        self.assertEqual(len(out["states"]), len(ts.prewhiten(signal)))
        self.assertEqual(out["posteriors"].shape[1], 2)


if __name__ == "__main__":
    unittest.main()
