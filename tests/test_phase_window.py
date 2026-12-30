import unittest

import numpy as np
import pandas as pd

from nnets_transformer.phases import rule, window


def curve(seed=0, n=100):
    """Flat, a fast rise, then flat."""
    return np.interp(np.arange(n), [0, 15, 25, n], [.1, .1, .8, .8]) + np.random.default_rng(seed).normal(0, .01, n)


def setting(score):
    return dict(task="t", model="m", frame=pd.DataFrame(dict(step=np.arange(len(score)) * 1000, score=score)))


def saved(score):
    cuts = rule.find_bends(score)
    return dict(task="t", model="m", cuts=[dict(at=int(b)) for b in cuts], transitions=rule.transitions(cuts, rule.refits(score)))


class Window(unittest.TestCase):
    def test_window_is_used_and_restored(self):
        score, before = np.r_[np.zeros(40), np.tile([0., 1.], 20), np.repeat([0., 1.] * 5, 4)], rule.TAIL
        with window.last(40):
            short = rule.inflation(score)
        with self.assertRaises(RuntimeError), window.last(80):
            raise RuntimeError
        self.assertEqual(rule.TAIL, before)
        self.assertNotEqual(short, rule.inflation(score))

    def test_same_window_recovers_everything(self):
        score = curve()
        settings, boundaries = window.results([setting(score)], [saved(score)], [rule.TAIL], workers=1)
        self.assertTrue(settings.same_cuts.all() and settings.same_kinds.all() and settings.fast_rise.all())
        self.assertGreaterEqual(len(boundaries), 2)
        self.assertTrue(boundaries.recovered_and_retained.all())
        self.assertEqual(settings.new_boundaries.sum(), 0)
        self.assertIn(f"all: {len(boundaries)} of {len(boundaries)} recovered", window.summary(settings, boundaries))

    def test_stops_when_saved_cuts_differ(self):
        score = curve()
        other = saved(score)
        other["cuts"][0]["at"] += 1
        with self.assertRaises(ValueError):
            window.results([setting(score)], [other], [rule.TAIL], workers=1)

    def test_recovery_is_within_three_checkpoints(self):
        firm, zone = dict(at=10, first=10, end=10), dict(at=10, first=8, end=15)
        self.assertTrue(window.near(firm, [13]))
        self.assertFalse(window.near(firm, [14]))
        self.assertTrue(window.near(zone, [18]) and window.near(zone, [5]))
        self.assertFalse(window.near(zone, [19]) or window.near(zone, [4]))


if __name__ == "__main__":
    unittest.main()
