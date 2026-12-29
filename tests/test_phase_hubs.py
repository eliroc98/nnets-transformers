import unittest

import numpy as np
import pandas as pd

from nnets_transformer.phases import hubs


class HubTests(unittest.TestCase):
    types = np.repeat(["a", "b"], 20)

    def hub(self, *at, rows=6):
        x = np.zeros((rows, 40), bool)
        x[:, list(at)] = True
        return x

    def test_jaccard_and_empty_sets(self):
        a, b = self.hub(0, 1, rows=1), self.hub(1, 2, rows=1)
        self.assertAlmostEqual(hubs.jaccard(a, b)[0, 0], 1 / 3)
        self.assertTrue(np.isnan(hubs.jaccard(a, self.hub(rows=1))[0, 0]))

    def test_kept_separates_same_component_from_same_type(self):
        rng = np.random.default_rng(0)
        same = hubs.between(np.r_[self.hub(0, 25), self.hub(0, 25)], self.types, [(0, 5), (6, 11)], ["Start", "Fall"], rng)[0]
        moved = hubs.between(np.r_[self.hub(0, 25), self.hub(3, 30)], self.types, [(0, 5), (6, 11)], ["Start", "Fall"], rng)[0]
        self.assertEqual(same["between"], 1)
        self.assertEqual(moved["between"], 0)
        self.assertLess(same["chance"], .15)

    def test_shuffling_keeps_types(self):
        order = hubs.shuffled(self.types, np.random.default_rng(0))
        self.assertEqual(sorted(order), list(range(40)))
        np.testing.assert_array_equal(self.types[order], self.types)

    def test_final_hubs(self):
        x = np.r_[self.hub(3, 25, rows=10), self.hub(0, 25, rows=20)]
        found, chance, count = hubs.final(x, self.types)
        self.assertEqual((found[0], found[-1], count), (.5, 1, 2))
        self.assertAlmostEqual(chance[0], 1 / 20)

    def test_two_hub_rules(self):
        value = np.r_[10, 9, 8, np.linspace(1, .5, 37)]
        rows = pd.DataFrame(dict(step=0, component=[f"c{i:02}" for i in range(40)], value=value))
        self.assertEqual(hubs.members(rows, [0], .95)[0].sum(), 2)
        self.assertGreaterEqual(hubs.members(rows, [0])[0].sum(), 3)
        self.assertEqual(hubs.members(rows.assign(value=0.), [0])[0].sum(), 0)

    def test_site(self):
        self.assertEqual(hubs.site("blocks.11.attn.hook_rot_q"), (11, "attn.rot_q"))
        self.assertEqual(hubs.site("hook_embed"), (-1, "embed"))

    def test_hub_page(self):
        import tempfile
        from pathlib import Path
        from nnets_transformer.phases import hubs_page as page
        steps, x = np.arange(12), np.eye(12)
        with tempfile.TemporaryDirectory() as folder:
            data = {}
            for m, n in (("m", 12), ("n", 10)):  # the second model lacks two checkpoints
                data[f"a|{m}|steps"] = steps[-n:]
                data.update({f"a|{m}|{r}": x[-n:, -n:] for r in page.NAMES})
            np.savez(Path(folder) / "hub_overlap.npz", **data)
            row = dict(task="a", model="m", metric="out_strength", i=0, j=1, a="Start", b="Fast rise", between=.5, inside=.8, chance=.2, own=True)
            pd.DataFrame([row, dict(row, own=False, between=.2)]).to_parquet(Path(folder) / "hub_between.parquet")
            pd.DataFrame(dict(task="a", model="m", metric="out_strength", step=steps, kind="Start", found=.5, chance=.2)).to_parquet(Path(folder) / "hub_final.parquet")
            calls = {}

            class App:
                def callback(self, *_):
                    return lambda f: calls.setdefault(f.__name__, f)
            page.build(folder, {"a": "A"}, {}, float, {}, ["m", "n"])[1](App())
            content = calls["_content"]("none", "m", "a")
            figures = [c.figure for c in content if hasattr(c, "figure")]
            self.assertEqual(len(figures), 3)
            self.assertAlmostEqual(figures[1].data[0].y[0], .5)  # (.5 - .2) / (.8 - .2)
            self.assertAlmostEqual(figures[1].data[1].y[0], 0)
            shared, z = page.overlap(data, [("a", "m"), ("a", "n")], "Sending")
            self.assertEqual((shared, z.shape), (list(range(2, 12)), (10, 10)))
            self.assertEqual(len(calls["_content"]("both", "m", "a")), len(content))
        self.assertIn("not been computed", str(calls["_content"]("none", "m", "a")))
