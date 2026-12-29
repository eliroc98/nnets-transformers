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


    def test_cuts_do_not_depend_on_the_units(self):
        rng = np.random.default_rng(0)
        signal = np.concatenate([rng.normal(level, .3, 50) for level in (0, 2, 5)])
        for scale in (1e-4, 1, 1e4):
            for options in ({"model": "rbf"}, {"model": "l2"}, {"model": "rbf", "log_transform": True}):
                bkps = ts.change_points(signal * scale, **options)
                self.assertEqual(bkps, ts.change_points(signal, **options))
                self.assertTrue(any(abs(b - 100) <= 2 for b in bkps), (scale, options, bkps))
        self.assertEqual(ts.change_points(signal * 1e4), [50, 100, 150])

    def test_log_finds_multiplicative_phases(self):
        rng = np.random.default_rng(0)
        signal = np.exp(np.concatenate([rng.normal(level, .1, 50) for level in (1, 3, 5)]))
        self.assertEqual(ts.change_points(signal, log_transform=True), [50, 100, 150])


@unittest.skipUnless(__import__("importlib").util.find_spec("hmmlearn"), "hmmlearn not installed")
class HmmRegimes(unittest.TestCase):
    def test_regimes_do_not_depend_on_the_units(self):
        rng = np.random.default_rng(0)
        signal = np.cumsum(np.concatenate([rng.normal(0, .05, 75), rng.normal(0, 1, 75)]))
        path = np.array(ts.regime_path(signal * 1e-4, n_states=2))
        self.assertGreater(abs(path[:75].mean() - path[75:].mean()), .9)
        self.assertEqual(ts.regime_path(signal * 1e4, n_states=2), path.tolist())

    def test_returns_state_path_and_posteriors(self):
        rng = np.random.default_rng(3)
        signal = np.concatenate([rng.normal(0, 0.1, 40), rng.normal(0, 2.0, 40)])
        out = ts.hmm_regimes(signal, n_states=2)
        self.assertEqual(len(out["states"]), len(ts.prewhiten(signal)))
        self.assertEqual(out["posteriors"].shape[1], 2)


@unittest.skipUnless(__import__("importlib").util.find_spec("ruptures"), "ruptures not installed")
class JointChangePoints(unittest.TestCase):
    def test_shared_jump_gives_one_breakpoint(self):
        # Two columns that both jump at the same step -> one shared breakpoint there.
        step = np.concatenate([np.zeros(30), np.ones(30) * 5])
        matrix = np.column_stack([step, step * 0.5 + 1])
        bkps = ts.joint_change_points(matrix, n_bkps=1)
        self.assertEqual(bkps[-1], 60)
        self.assertTrue(28 <= bkps[0] <= 32)

    def test_1d_input_is_accepted(self):
        signal = np.concatenate([np.zeros(30), np.ones(30) * 5])
        self.assertEqual(ts.joint_change_points(signal, n_bkps=1)[-1], 60)

    def test_rbf_detects_shared_jump_at_many_columns(self):
        # Kernel cost is dimension-pooled: the penalty must NOT scale with d or it misses real breaks.
        rng = np.random.default_rng(20)
        cols = [np.concatenate([np.zeros(60), np.ones(60) * 5]) + rng.normal(0, 0.3, 120)
                for _ in range(10)]
        bkps = ts.joint_change_points(np.column_stack(cols), model="rbf")
        self.assertTrue(any(55 <= b <= 65 for b in bkps[:-1]), bkps)

    def test_constant_columns_do_not_shred_noise(self):
        noise = np.random.default_rng(0).normal(size=150)
        matrix = np.column_stack([noise] + [np.zeros(150)] * 9)
        self.assertEqual(ts.joint_change_points(matrix, model="rbf"), [150])

    def test_l2_penalty_scales_with_dimension_so_noise_is_not_shredded(self):
        # Additive cost grows with d; the d-scaled penalty must keep pure noise from over-segmenting.
        rng = np.random.default_rng(21)
        matrix = rng.normal(0, 1.0, size=(120, 10))
        bkps = ts.joint_change_points(matrix, model="l2")
        self.assertLessEqual(len(bkps) - 1, 3, bkps)  # a few spurious cuts at most, not shredded


@unittest.skipUnless(__import__("importlib").util.find_spec("hmmlearn"), "hmmlearn not installed")
class JointRegimePath(unittest.TestCase):
    def test_path_length_matches_input(self):
        rng = np.random.default_rng(12)
        calm = rng.normal(0, 0.1, size=(40, 3))
        wild = rng.normal(0, 2.0, size=(40, 3))
        matrix = np.concatenate([calm, wild])
        path = ts.joint_regime_path(matrix, n_states=2)
        self.assertEqual(len(path), len(matrix))
        self.assertTrue(all(isinstance(s, int) for s in path))

    def test_short_input_returns_single_phase(self):
        self.assertEqual(ts.joint_regime_path(np.zeros((2, 3)), n_states=2), [0, 0])

    def test_independent_columns_still_label_every_step(self):
        rng = np.random.default_rng(13)
        matrix = np.column_stack([np.cumsum(rng.normal(size=60)) for _ in range(3)])
        path = ts.joint_regime_path(matrix, n_states=3)
        self.assertEqual(len(path), 60)


if __name__ == "__main__":
    unittest.main()
