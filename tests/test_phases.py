import unittest

import numpy as np

from nnets_transformer.phases.rule import crossing, phases, placements

STEPS = np.r_[0, 2 ** np.arange(10), np.arange(1, 90) * 1000]


def ramp(start, end, first, last):
    return np.interp(np.arange(len(STEPS)), [first, last], [start, end])


class Rule(unittest.TestCase):
    def test_ramp_gives_three_phases(self):
        p = phases(STEPS, ramp(.5, 1., 20, 40))
        self.assertEqual(p["kind"], "learned")
        self.assertEqual((p["onset"], p["saturation"]), (22, 38))
        self.assertEqual(sum(p["lengths"]), len(STEPS))

    def test_flat_falling_and_small(self):
        self.assertEqual(phases(STEPS, np.full(len(STEPS), .5))["kind"], "not learned")
        self.assertEqual(phases(STEPS, ramp(.5, .2, 20, 40))["kind"], "not learned")
        self.assertEqual(phases(STEPS, ramp(.5, .56, 20, 40))["kind"], "small gain")

    def test_lost(self):
        y = ramp(.0, .5, 15, 25)
        y[60:] = .05
        p = phases(STEPS, y)
        self.assertEqual((p["kind"], p["lengths"]), ("lost", None))

    def test_one_outlier_does_not_move_the_phases(self):
        y = ramp(.5, 1., 20, 40)
        y[70] = .5
        self.assertEqual(phases(STEPS, y)["saturation"], 38)

    def test_crossings_differ_after_a_dip(self):
        curve = np.array([0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1.])
        self.assertEqual([crossing(curve, .5, h) for h in ("first", "sustained", "stay")], [1, 3, 9])
        self.assertIsNone(crossing(curve, 2, "stay"))

    def test_placements(self):
        self.assertEqual(placements((12, 6, 100)), 102)
        self.assertEqual(placements((5, 6, 5)), 0)


if __name__ == "__main__":
    unittest.main()
