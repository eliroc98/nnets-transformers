import unittest
import numpy as np
import pandas as pd

from nnets_transformer.analysis.features import (
    trajectory_features, metric_features, composition_features, feature_tables,
)


def _tables():
    # One trajectory, one threshold, two steps, four components under a single centrality metric.
    checkpoints = pd.DataFrame([
        dict(trajectory_id="t1", threshold=0.7, step=0, task="ioi",
             replacement_condition="zero/noising", clean_score=-2.0, num_edges=0,
             active_nodes=0, num_nodes=4, density=0.0, admissible_density=0.0, measurement_coverage=1.0),
        dict(trajectory_id="t1", threshold=0.7, step=1, task="ioi",
             replacement_condition="zero/noising", clean_score=3.0, num_edges=5,
             active_nodes=4, num_nodes=4, density=0.4, admissible_density=0.4, measurement_coverage=1.0),
    ])
    behavior = pd.DataFrame([dict(trajectory_id="t1", metric="logit_difference", clean_score=-2.0)])
    rows = []
    for step, values in [(0, dict(A=1, B=1, C=1, D=1)), (1, dict(A=9, B=1, C=2, D=1))]:
        for comp, val in values.items():
            rows.append(dict(trajectory_id="t1", threshold=0.7, resolution="component",
                             graph_version="v2", metric="in_strength", step=step,
                             component=comp, value=float(val)))
    components = pd.DataFrame(rows)
    inventory = pd.DataFrame({"component": ["A", "B", "C", "D"],
                              "site": ["attn.z", "mlp.post", "attn.z", "mlp.post"]})
    return dict(checkpoints=checkpoints, behavior=behavior, components=components, inventory=inventory)


class TrajectoryFeatures(unittest.TestCase):
    def test_oriented_score_and_liveness(self):
        out = trajectory_features(_tables()["checkpoints"], _tables()["behavior"])
        # logit_difference is higher-better -> orientation is identity.
        self.assertTrue(np.array_equal(out.oriented_clean_score, out.clean_score))
        self.assertEqual(out.set_index("step").is_live.to_dict(), {0: False, 1: True})


class MetricFeatures(unittest.TestCase):
    def test_concentration_rises_and_hub_columns_present(self):
        out = metric_features(_tables()["components"], quantiles=(.5, .9))
        for column in ("mean", "median", "max", "gini", "top5_share", "size", "churn", "final_jaccard"):
            self.assertIn(column, out.columns)
        step1 = out[(out.step == 1) & (out["quantile"] == .5)].gini.iloc[0]
        step0 = out[(out.step == 0) & (out["quantile"] == .5)].gini.iloc[0]
        self.assertGreater(step1, step0)  # A dominates at step 1


class CompositionAndOrchestration(unittest.TestCase):
    def test_composition_fractions_sum_to_one(self):
        out = composition_features(_tables()["components"], _tables()["inventory"], quantiles=(.5,))
        for (_, _), chunk in out.groupby(["step", "quantile"]):
            self.assertAlmostEqual(chunk.fraction.sum(), 1.0, places=6)

    def test_feature_tables_returns_all_three(self):
        out = feature_tables(_tables(), quantiles=(.9,))
        self.assertEqual(set(out), {"trajectory_features", "trajectory_metric_features", "hub_composition"})


if __name__ == "__main__":
    unittest.main()
