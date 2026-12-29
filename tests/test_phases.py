import unittest

import numpy as np

from nnets_transformer.phases.rule import fate, find_bends, phases, refits, stretches, support, transitions, without_dips

STEPS = np.r_[0, 2 ** np.arange(10), np.arange(1, 144) * 1000]
N = len(STEPS)


def curve(at, height, seed=0, sd=.01):
    e = np.random.default_rng(seed).normal(0, sd, N)
    e[:11] *= .1  # real scores hardly move near initialization
    return .5 + np.interp(np.arange(N), at, height) + e


class Phases(unittest.TestCase):
    def check(self, at, height, near=3, **options):
        for seed in range(4):
            bends = find_bends(curve(at, height, seed, **options))
            self.assertEqual(len(bends), len(at) - 2, bends)
            self.assertTrue(all(abs(a - b) <= near for a, b in zip(bends, at[1:-1])), bends)

    def test_the_number_of_phases_comes_from_the_curve(self):
        self.check([0, N - 1], [0, 0])
        self.check([0, N - 1], [0, .4])
        self.check([0, 12, 17, N - 1], [0, 0, .4, .4])
        self.check([0, 12, 20, 40, 60, N - 1], [0, 0, .4, .2, .4, .4])

    def test_any_order_and_direction(self):
        y = curve([0, 40, 60, 100, N - 1], [.4, .4, .1, .1, .3], 1)
        self.assertEqual([p["direction"] for p in phases(STEPS, y)["parts"]], ["flat", "falling", "flat", "rising"])

    def test_parts_cover_every_checkpoint(self):
        p = phases(STEPS, curve([0, 12, 17, N - 1], [0, 0, .4, .4]))
        self.assertEqual(sum(q["checkpoints"] for q in p["parts"]), N)
        self.assertEqual([q["first"] for q in p["parts"][1:]], p["bends"])
        self.assertAlmostEqual(p["parts"][1]["gain"], .4, delta=.05)

    def test_isolated_dips_are_not_phases(self):
        y = curve([0, 12, 17, N - 1], [0, 0, .4, .4], 2)
        clean = find_bends(y)
        y[[50, 90, 91, 120]] -= .2
        self.assertEqual(len(find_bends(y)), len(clean))

    def test_jumps_survive_the_dip_filter(self):
        y = np.r_[np.zeros(20), np.ones(20)] + np.random.default_rng(0).normal(0, .01, 40)
        self.assertLess(np.abs(without_dips(y) - y).max(), .1)

    def test_support_is_high_for_a_clear_bend(self):
        y = curve([0, 12, 17, N - 1], [0, 0, .4, .4], 3)
        self.assertGreater(min(support(find_bends(y), refits(y, draws=10))), .8)

    def test_fate_of_a_cut(self):
        out = fate([10, 50], [[10, 51], [11, 70], [9], [10, 12, 30]])
        self.assertEqual(out[0], dict(returns=1., moves=0., vanishes=0.))
        self.assertEqual(out[1], dict(returns=.25, moves=.5, vanishes=.25))

    def test_treatment_of_each_kind_of_cut(self):
        again = [[10, 40 + k, 90] if k % 2 else [10, 40 + k] for k in range(20)]
        cuts = transitions([10, 50, 90], again)
        self.assertEqual([c["kind"] for c in cuts], ["firm", "zone", "merged"])
        self.assertTrue(40 <= cuts[1]["first"] < 50 < cuts[1]["end"] <= 59)
        self.assertEqual(stretches(cuts, 120), [(0, 10), (10, cuts[1]["first"]), (cuts[1]["end"], 119)])

    def test_overlapping_zones_become_one(self):
        again = [[30 + 3 * k, 60] for k in range(8)] + [[30, 45 + 3 * k] for k in range(8)]
        cuts = [c for c in transitions([30, 60], again) if c["kind"] == "zone"]
        self.assertLessEqual(len(cuts), 1)

    def test_learned_is_a_label_added_afterwards(self):
        kind = lambda *a: phases(STEPS, curve(*a))["kind"]
        self.assertEqual(kind([0, 12, 17, N - 1], [0, 0, .4, .4]), "learned")
        self.assertEqual(kind([0, 12, 17, 60, 70, N - 1], [0, 0, .4, .4, -.1, -.1]), "not kept")
        self.assertEqual(kind([0, 40, 60, N - 1], [0, 0, -.3, -.3]), "no rise")

    def test_constant_score(self):
        self.assertEqual(phases(STEPS, np.full(N, .5))["kind"], "no rise")


class LocalNoise(unittest.TestCase):
    def test_quiet_start_is_not_hidden_by_late_noise(self):
        x = np.arange(154.)
        for seed in range(5):
            noise = np.random.default_rng(seed).normal(size=154) * np.where(x < 12, .0001, .025)
            bends = find_bends(np.interp(x, [0, 11, 15, 33, 153], [.5, .5, .37, .31, .31]) + noise)
            self.assertTrue(any(abs(b - 11) <= 2 for b in bends), bends)


if __name__ == "__main__":
    unittest.main()
