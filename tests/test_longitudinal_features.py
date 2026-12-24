import unittest
import numpy as np
import pandas as pd

from nnets_transformer.analysis.longitudinal import (
    gini, topk_share, role_dynamics_grid, hub_composition, elbow_index, hub_set, ELBOW_QUANTILE,
)


class Elbow(unittest.TestCase):
    def test_finds_knee_of_sharp_drop(self):
        # Three dominant values then a flat tail -> elbow around index 2.
        index = elbow_index([10, 9, 8, 1, 1, 1, 1, 1, 1, 1])
        self.assertIn(index, (1, 2, 3))

    def test_none_for_short_input(self):
        self.assertIsNone(elbow_index([1, 2]))


class HubSet(unittest.TestCase):
    def test_quantile_matches_upper_tail(self):
        values = pd.Series({"a": 10.0, "b": 9.0, "c": 1.0, "d": 1.0, "e": 1.0})
        self.assertEqual(hub_set(values, 0.9), {"a"})

    def test_elbow_topk_never_empty_and_takes_the_knee(self):
        values = pd.Series({"a": 10.0, "b": 9.0, "c": 8.0, "d": 1.0, "e": 1.0, "f": 1.0})
        selected = hub_set(values, ELBOW_QUANTILE)
        self.assertTrue(selected)  # elbow set is non-empty while components exist
        self.assertTrue({"a", "b", "c"} & selected)

    def test_elbow_on_tiny_input_keeps_at_least_one(self):
        self.assertEqual(len(hub_set(pd.Series({"a": 1.0, "b": 2.0}), ELBOW_QUANTILE)), 1)

    def test_elbow_empty_when_all_values_zero(self):
        # betweenness is 0 for every component under mean-pos: no hub tail, so invent nothing
        # (previously returned the first-sorting component, usually hook_embed).
        values = pd.Series({"hook_embed": 0.0, "a": 0.0, "b": 0.0, "c": 0.0})
        self.assertEqual(hub_set(values, ELBOW_QUANTILE), set())

    def test_elbow_empty_when_all_values_equal_nonzero(self):
        values = pd.Series({"a": 3.0, "b": 3.0, "c": 3.0, "d": 3.0})
        self.assertEqual(hub_set(values, ELBOW_QUANTILE), set())

    def test_elbow_nonempty_with_a_single_dominant_node(self):
        # A genuine tail (one node clearly above a flat floor) must still yield a hub.
        values = pd.Series({"a": 10.0, "b": 0.0, "c": 0.0, "d": 0.0})
        self.assertTrue(hub_set(values, ELBOW_QUANTILE))


class Concentration(unittest.TestCase):
    def test_gini_zero_for_uniform(self):
        self.assertAlmostEqual(gini([5.0, 5.0, 5.0, 5.0]), 0.0, places=6)

    def test_gini_higher_when_concentrated(self):
        spread = gini([1.0, 1.0, 1.0, 1.0])
        concentrated = gini([0.0, 0.0, 0.0, 10.0])
        self.assertGreater(concentrated, spread)

    def test_gini_handles_empty_and_zero(self):
        self.assertEqual(gini([]), 0.0)
        self.assertEqual(gini([0.0, 0.0]), 0.0)

    def test_topk_share_bounds(self):
        self.assertAlmostEqual(topk_share([1.0, 1.0, 1.0, 1.0], k=2), 0.5)
        self.assertAlmostEqual(topk_share([0.0, 0.0, 9.0], k=1), 1.0)


class HubTables(unittest.TestCase):
    def setUp(self):
        # Two steps, four components; A dominates throughout, B overtakes C at the later step.
        base = dict(run_id="r", threshold=0.7, resolution="component", graph_version="v2",
                    metric="in_strength")
        records = []
        for step, values in [(0, dict(A=9, B=1, C=2, D=1)), (1, dict(A=9, B=8, C=2, D=1))]:
            for comp, val in values.items():
                records.append(base | {"step": step, "component": comp, "value": float(val)})
        self.components = pd.DataFrame(records)
        self.inventory = pd.DataFrame({"component": ["A", "B", "C", "D"],
                                       "site": ["attn.z", "mlp.post", "attn.z", "mlp.post"]})

    def test_role_dynamics_grid_covers_quantiles(self):
        grid = role_dynamics_grid(self.components, quantiles=(.5, .9))
        self.assertEqual(set(grid["quantile"].unique()), {0.5, 0.9})

    def test_hub_composition_sums_to_one_per_step(self):
        comp = hub_composition(self.components, self.inventory, quantile=.5)
        for step, chunk in comp.groupby("step"):
            self.assertAlmostEqual(chunk.fraction.sum(), 1.0, places=6)
        self.assertEqual(set(comp.type.unique()) - {"attn.z", "mlp.post"}, set())


if __name__ == "__main__":
    unittest.main()
