import unittest

import numpy as np

from nnets_transformer.phases.controls import change, changes, swap_test

TASKS = ["a", "b", "c", "d", "e"]


def models(own, seed=0, n=100):
    """Tasks that rise at different times; the metric follows its own task (own=True) or only training (own=False)."""
    rng, out, time = np.random.default_rng(seed), [], np.arange(n)
    for _ in range(4):
        model = {}
        for i, t in enumerate(TASKS):
            at = 10 + 15 * i
            score = np.interp(time, [at, at + 8], [0, 1]) + rng.normal(0, .02, n)
            metric = time / n * 3 + (score if own else 0) + rng.normal(0, .05, n)
            model[t] = dict(steps=time * 1000, score=score, metrics=metric[:, None], stretches=[(0, at), (at, at + 8), (at + 8, n - 1)])
        out.append(model)
    return out


class Controls(unittest.TestCase):
    def test_change_of_a_line(self):
        self.assertAlmostEqual(change(np.arange(20.)[:, None] * 2, 5, 10)[0], 10)

    def test_metric_that_follows_its_own_task_is_found(self):
        out = swap_test(changes(models(True), TASKS), 5)
        self.assertGreater(out["r"][0], .5)
        self.assertAlmostEqual(out["p"][0], 1 / 120)

    def test_metric_that_follows_training_is_not(self):
        p = [swap_test(changes(models(False, s), TASKS), 5)["p"][0] for s in range(20)]
        self.assertLessEqual(np.mean(np.array(p) <= .05), .2)

    def test_different_checkpoints_are_refused(self):
        bad = models(True)
        bad[0]["b"]["steps"] = bad[0]["b"]["steps"] + 1
        with self.assertRaises(ValueError):
            changes(bad, TASKS)


if __name__ == "__main__":
    unittest.main()
