import unittest

import numpy as np

from nnets_transformer.phases.rule import phases, trend

STEPS = np.r_[0, 2 ** np.arange(10), np.arange(1, 144) * 1000]
N = len(STEPS)


def noise(seed, sd=.01):
    e = np.random.default_rng(seed).normal(0, sd, N)
    e[:11] *= .1  # real scores hardly move near initialization
    return e


def rise(length, height=.4, first=20):
    return .5 + np.interp(np.arange(N), [first - 1, first - 1 + length], [0, height])


class Rule(unittest.TestCase):
    def test_slow_rise(self):
        for seed in range(5):
            p = phases(STEPS, rise(30) + noise(seed))
            self.assertEqual((p["kind"], p["strong"]), ("learned", True))
            self.assertTrue(11 <= p["start"] <= 24, p["start"])
            self.assertTrue(40 <= p["stable"] <= 60, p["stable"])
            self.assertEqual(sum(p["lengths"]), N)

    def test_jump_is_not_stable_before_it_happens(self):
        for seed in range(5):
            p = phases(STEPS, rise(1) + noise(seed))
            self.assertEqual(p["kind"], "learned")
            self.assertTrue(20 <= p["stable"] <= 26, p["stable"])

    def test_dips_during_the_rise_are_allowed(self):
        y = rise(30) + noise(1)
        y[[28, 29, 36]] -= .15
        p = phases(STEPS, y)
        self.assertEqual(p["kind"], "learned")
        self.assertGreater(p["stable"], 36)

    def test_dip_before_learning_is_not_a_start(self):
        y = rise(10, first=40) + noise(2)
        y[12:36] -= .2
        self.assertGreaterEqual(phases(STEPS, y)["start"], 36)

    def test_falling_never_starts_and_noisier_flat_rarely_does(self):
        self.assertEqual(phases(STEPS, rise(30, -.3) + noise(3))["kind"], "no start")
        starts = [phases(STEPS, .5 + noise(s, .03))["start"] is not None for s in range(100)]
        self.assertLess(np.mean(starts), .2)

    def test_lost_rise_is_not_kept(self):
        y = rise(10) + noise(4)
        y[100:] = .45 + noise(4)[100:]
        self.assertEqual(phases(STEPS, y)["kind"], "not kept")

    def test_constant_beginning_needs_no_minimum(self):
        y = np.r_[np.zeros(20), np.linspace(.01, .5, 30), np.full(N - 50, .5)] + np.r_[np.zeros(20), noise(5)[20:]]
        self.assertEqual(phases(STEPS, y)["kind"], "learned")

    def test_trend(self):
        self.assertGreater(trend(np.arange(10.)), 3)
        self.assertEqual(trend(np.ones(10)), 0)
        self.assertLess(trend(np.arange(10.), 4.), trend(np.arange(10.)))


if __name__ == "__main__":
    unittest.main()
