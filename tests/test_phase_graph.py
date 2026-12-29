import unittest

import numpy as np
import pandas as pd

from nnets_transformer.phases.graph import QUANTILES, against_nearby, aligned, alike, compare, correlation, distributions, overlap, profiles, spread


class Graph(unittest.TestCase):
    def test_overlap(self):
        a = np.arange(5.)[:, None]
        self.assertEqual([overlap(a, a + 10)[0], overlap(a, a - 10)[0], overlap(a, a)[0]], [1, -1, 0])

    def test_spread_ignores_the_trend(self):
        self.assertAlmostEqual(spread(np.arange(20.)[:, None])[0], 0)

    def test_every_checkpoint_is_in_one_phase(self):
        rows = distributions(np.random.default_rng(0).normal(size=(40, 2)), [(0, 10), (10, 25), (25, 39)])
        self.assertEqual([r["checkpoints"] for r in rows], [10, 15, 15])

    def test_short_phases_are_not_compared(self):
        x = np.random.default_rng(0).normal(size=(40, 1))
        self.assertIsNone(compare(x, (0, 4), (4, 39), np.ones(1)))
        self.assertTrue(np.isnan(compare(x, (0, 6), (6, 39), np.ones(1))["spread"][0]))

    def test_phases_line_up_on_the_main_rise(self):
        score = np.r_[np.zeros(10), np.linspace(0, 1, 5), np.ones(25)]
        out = aligned(score, [(0, 10), (10, 15), (15, 30), (30, 39)])
        self.assertEqual(out["across the main rise"], ((0, 10), (15, 30)))
        self.assertEqual(out["after it, to the end"], ((15, 30), (30, 39)))

    def test_slowing_drift_is_not_special_but_a_step_is(self):
        t, rng = np.arange(150), np.random.default_rng(0)
        drift = np.log1p(t)[:, None] * 5 + rng.normal(size=(150, 60))
        run = lambda x: against_nearby(x, t * 1000, (30, 60), (60, 149))["level"].mean()
        self.assertLess(abs(run(drift) - .5), .1)
        self.assertGreater(run(drift + 20 * (t >= 60)[:, None]), .9)

    def test_alike(self):
        rng, tasks, sizes = np.random.default_rng(1), np.repeat(list("abcde"), 6), np.tile(range(6), 5)
        by_size = rng.normal(size=(6, 40))[sizes] + rng.normal(size=(30, 40)) * .5
        out = alike(by_size, tasks, sizes, draws=200)
        self.assertGreater(out["same_size"], out["same_task"] + .3)
        self.assertLess(out["p_size"], .02)
        self.assertGreater(out["p_task"], .02)

    def test_similarity_is_not_automatic(self):
        rng = np.random.default_rng(2)

        def mean(shared):
            rows = []
            for phase in (1, 2):
                for model in range(12):
                    level = rng.normal(size=40) + shared * (3 if phase == 1 else -3)
                    for m in range(40):
                        q = np.quantile(level[m] + rng.normal(size=60), [.05, .25, .5, .75, .95])
                        rows.append(dict(metric=f"m{m}", task="a", model=model, phase=phase, **dict(zip(QUANTILES, q))))
            return correlation(profiles(pd.DataFrame(rows))[1])[np.triu_indices(12, 1)].mean()

        self.assertLess(abs(mean(np.zeros(40))), .15)  # unrelated settings
        self.assertGreater(mean(np.where(np.arange(40) % 2, 1, -1)), .6)  # metrics move alike


if __name__ == "__main__":
    unittest.main()
