import unittest

import numpy as np

from nnets_transformer.phases.rule import flat_limit, phases, sustained

STEPS = np.r_[0, 2 ** np.arange(10), np.arange(1, 90) * 1000]
NOISE = np.random.default_rng(0).normal(0, .004, len(STEPS))


def ramp(start, end, first, last):
    return np.interp(np.arange(len(STEPS)), [first, last], [start, end]) + NOISE


class Rule(unittest.TestCase):
    def test_ramp(self):
        p = phases(STEPS, ramp(.5, 1., 20, 40))
        self.assertEqual((p["kind"], p["strong"], p["start"]), ("learned", True, 21))
        self.assertAlmostEqual(p["settled"], 38, delta=1)
        self.assertEqual(sum(p["lengths"]), len(STEPS))

    def test_flat_or_falling_never_starts(self):
        for y in (.5 + NOISE, ramp(.5, .2, 20, 40)):
            self.assertEqual((phases(STEPS, y)["kind"], phases(STEPS, y)["start"]), ("no start", None))

    def test_dip_before_learning_is_not_a_start(self):
        y = ramp(.5, 1., 30, 40)
        y[12:20] -= .2
        self.assertGreaterEqual(phases(STEPS, y)["start"], 30)

    def test_short_spike_is_not_a_start(self):
        y = .5 + NOISE
        y[30:34] = .9
        self.assertIsNone(phases(STEPS, y)["start"])

    def test_rise_that_is_lost(self):
        y = .5 + NOISE
        y[20:30] = .9
        p = phases(STEPS, y)
        self.assertEqual((p["kind"], p["start"], p["lengths"]), ("not kept", 20, None))

    def test_constant_beginning_needs_a_minimum_rise(self):
        y = np.r_[np.zeros(11), np.full(40, .001), np.full(len(STEPS) - 51, .4)]
        self.assertEqual(phases(STEPS, y)["start"], 51)
        self.assertEqual(phases(STEPS, y, min_rise=0.)["start"], 11)
        self.assertEqual(flat_limit(np.zeros(5)), (0., .01))

    def test_sustained(self):
        self.assertEqual(sustained(np.array([1, 0, 1, 1, 1], bool), 3), 2)
        self.assertIsNone(sustained(np.array([1, 0, 1, 1], bool), 3))


if __name__ == "__main__":
    unittest.main()
