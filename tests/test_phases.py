import unittest

import numpy as np

from nnets_transformer.phases.rule import Split, by_number, describe, fate, find_bends, phases, refits, stretches, support, transitions, without_dips

STEPS = np.r_[0, 2 ** np.arange(10), np.arange(1, 144) * 1000]
N = len(STEPS)


def curve(at, height, seed=0, sd=.01, quiet=True):
    e = np.random.default_rng(seed).normal(0, sd, N)
    e[:11] *= .1 if quiet else 1  # real scores hardly move near initialization
    return .5 + np.interp(np.arange(N), at, height) + e


class Phases(unittest.TestCase):
    def check(self, at, height, near=3, **options):
        right = []
        for seed in range(12):
            bends = find_bends(curve(at, height, seed, quiet=False, **options))
            right.append(len(bends) == len(at) - 2 and all(abs(a - b) <= near for a, b in zip(bends, at[1:-1])))
        self.assertGreaterEqual(sum(right), 10)

    def test_the_number_of_phases_comes_from_the_curve(self):
        self.check([0, N - 1], [0, 0])
        self.check([0, N - 1], [0, .4])
        self.check([0, 12, 17, N - 1], [0, 0, .4, .4])
        self.check([0, 12, 20, 40, 60, N - 1], [0, 0, .4, .2, .4, .4])

    def test_any_order_and_direction(self):
        y = curve([0, 40, 60, 100, N - 1], [.4, .4, .1, .1, .3], 2, quiet=False)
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

    def test_overlapping_zones_become_one(self):  # one bend per refit, so nothing shows that there are two
        again = [[30 + 2 * k] for k in range(16)]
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

    def test_a_curved_rise_does_not_hide_the_slowdown_after_it(self):
        x, found = np.arange(154.), []
        for seed in range(6):
            y = np.interp(x, [0, 11, 12, 13, 14, 15, 40, 153], [.5, .5, .74, .85, .88, .9, .96, .97])
            y = y + np.random.default_rng(seed).normal(size=154) * np.where(x < 11, .0004, np.interp(x, [11, 40, 153], [.01, .007, .004]))
            found.append(any(20 <= b <= 60 for b in find_bends(y)))
        self.assertGreaterEqual(sum(found), 5)

    def test_the_fit_stays_within_the_observed_scores(self):
        y = curve([0, 11, 13, N - 1], [0, 0, .49, .49], 1, .003)
        line = describe(y, [11, 14, 17])[1]
        self.assertTrue(y.min() - 1e-9 <= line.min() and line.max() <= y.max() + 1e-9)

    def test_a_change_of_noise_alone_is_a_cut(self):
        for seed in range(5):
            y = .9 + np.random.default_rng(seed).normal(size=N) * np.where(np.arange(N) < 70, .03, .006)
            bends = find_bends(y)
            self.assertTrue(any(abs(b - 70) <= 8 for b in bends), bends)
            noise = [p["noise"] for p in describe(y, bends)[0]]
            self.assertGreater(noise[0], 2 * noise[-1])

    def test_the_fast_noise_is_the_noise_of_the_fit(self):
        y = curve([0, 12, 17, N - 1], [0, 0, .4, .4], 1)
        for time in (None, np.r_[0, 2. ** np.arange(10), 1000 * np.arange(1, N - 10)]):
            split = Split(y, time=time)
            for bends in ([], [12], [12, 17], [5, 12, 17, 60, 100]):
                np.testing.assert_allclose(split.noises(bends), split.fit(bends)[2], rtol=1e-5)

    def test_a_phase_of_three_checkpoints_survives_the_refits(self):
        y = curve([0, 12, 15, 60, N - 1], [0, 0, -.2, 0, 0], 3)
        bends = find_bends(y)
        kinds = [c["kind"] for c in transitions(bends, refits(y, draws=20))]
        self.assertTrue({12, 15} <= set(bends) and kinds[bends.index(12)] == kinds[bends.index(15)] == "firm", (bends, kinds))

    def test_a_turn_is_a_cut(self):
        bends = find_bends(curve([0, 75, N - 1], [0, .1, 0], 2, .01, quiet=False))
        self.assertTrue(len(bends) == 1 and abs(bends[0] - 75) <= 8, bends)

    def test_error_falls_and_price_rises_with_the_number_of_cuts(self):
        y = curve([0, 12, 17, N - 1], [0, 0, .4, .4], 1, quiet=False)
        found = by_number(y, most=5)
        self.assertEqual([len(b) for b, _, _ in found], list(range(6)))
        self.assertEqual(int(np.argmin([e + p for _, e, p in found])), 2)

    def test_small_changes_are_flat(self):
        last = lambda end, sd: describe(curve([0, 12, 17, N - 1], [0, 0, .4, end], 0, sd), [12, 17])[0][-1]["direction"]
        self.assertEqual(last(.43, .005), "rising")  # 7% of the range, but six times the noise
        self.assertEqual(last(.43, .03), "flat")  # the same change within the noise
        self.assertEqual(last(.405, .001), "flat")  # clear but tiny

    def test_overlapping_zones_with_two_bends_keep_the_phase_between(self):
        again = [[10, 30 + 2 * (k % 10), 70 - 2 * (k % 10)] for k in range(40)]
        cuts = [c for c in transitions([10, 41, 59], again) if c["kind"] == "zone"]
        self.assertEqual(len(cuts), 2)
        self.assertGreaterEqual(cuts[1]["first"] - cuts[0]["end"], 5)


if __name__ == "__main__":
    unittest.main()
