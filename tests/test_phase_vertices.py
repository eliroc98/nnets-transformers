import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from nnets_transformer.analysis.features import metric_features
from nnets_transformer.analysis.graphs import centralities
from nnets_transformer.analysis.longitudinal import ELBOW_QUANTILE, hub_set
from nnets_transformer.analysis.vertices import active, compact, lowest_similarity, restrict
from nnets_transformer.phases import chance, hubs
from nnets_transformer.phases.graph import left_out, load, size_free

NAMES = [f"v{i:02}" for i in range(12)]


def edges(seed=0, used=8, count=14):
    """Edges among the first of the twelve vertices, each to a higher number."""
    rng = np.random.default_rng(seed)
    pairs = [(i, j) for i in range(used) for j in range(i + 1, used)]
    at = rng.choice(len(pairs), count, replace=False)
    source, target = np.array(pairs)[at].T
    return source, target, rng.uniform(.1, .9, count)


def graph(source, target, strength, nodes):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from((NAMES[a], NAMES[b], dict(weight=w, distance=1 / (w + 1e-8))) for a, b, w in zip(source, target, strength))
    return g


def table(values, threshold=.9, step=0):
    return pd.DataFrame([dict(trajectory_id="t", resolution="component", graph_version="v", threshold=threshold, step=step, metric=m, component=c, value=v)
                         for m, by in values.items() for c, v in by.items()])


class VertexTests(unittest.TestCase):
    def test_rescaled_values_equal_the_active_subgraph(self):
        for seed in range(5):
            e = edges(seed)
            used = sorted({NAMES[i] for i in (*e[0], *e[1])})
            rows = table(centralities(graph(*e, NAMES)))
            got = restrict(rows, rows.component.isin(used).to_numpy()).set_index(["metric", "component"]).value
            for metric, by in centralities(graph(*e, used)).items():
                for name in NAMES:
                    if name in by:
                        self.assertAlmostEqual(got[metric, name], by[name], places=5, msg=metric)
                    else:
                        self.assertTrue(np.isnan(got[metric, name]))

    def test_all_active_changes_nothing(self):
        rows = table({"betweenness": dict(zip(NAMES, range(12))), "closeness_in": dict(zip(NAMES, range(12)))})
        pd.testing.assert_frame_equal(restrict(rows, np.ones(len(rows), bool)), rows.assign(value=rows.value.astype(float)))

    def test_two_active_vertices(self):
        rows = table(centralities(graph([0], [1], [.5], NAMES)))
        got = restrict(rows, rows.component.isin(NAMES[:2]).to_numpy())
        self.assertTrue(np.isfinite(got.value[got.component.isin(NAMES[:2])]).all())
        self.assertEqual(got[got.metric == "betweenness"].value.max(), 0)

    def test_active_comes_from_edges_not_strength(self):
        e = pd.DataFrame(dict(step=0, source=["v00", "v02"], target=["v01", "v03"], similarity=[.5, 1.]))
        rows = pd.concat([table({"in_strength": dict.fromkeys(NAMES[:5], 0.)}, h) for h in (.5, .9, 1.)])
        on = pd.Series(active(rows, lowest_similarity(e)), pd.MultiIndex.from_frame(rows[["threshold", "component"]]))
        self.assertEqual(on[.5].sum(), 0)  # an edge needs a similarity below the threshold
        self.assertEqual(list(on[.9]), [True, True, False, False, False])
        self.assertEqual(list(on[1.]), [True, True, True, True, False])  # weight 0 is still an edge

    def test_summaries_and_hubs_leave_inactive_out(self):
        values = dict(zip(NAMES, [5., 4., 1., 1., 1., 1.] + [0.] * 6))
        rows = pd.concat([table({"in_strength": values}, step=s) for s in (0, 1)], ignore_index=True)
        got = metric_features(restrict(rows, (rows.value > 0).to_numpy()), (ELBOW_QUANTILE,))
        self.assertAlmostEqual(got["mean"][0], 13 / 6)
        self.assertEqual((got["median"][0], got["churn"][1]), (1, 0))
        with_all = metric_features(rows, (ELBOW_QUANTILE,))
        self.assertAlmostEqual(with_all["mean"][0], 13 / 12)
        self.assertEqual(with_all["median"][0], .5)

    def test_random_network_measures(self):
        a, b, w = edges(3)
        small = compact(a, b)
        np.testing.assert_allclose(chance.measure(a, b, w, 12, vertices="active"), chance.measure(small[0], small[1], w, small[2]))
        g = graph(a, b, w, sorted({NAMES[i] for i in (*a, *b)}))
        c = centralities(g)
        want = [np.mean(list(c["betweenness"].values())), np.mean(list(c["closeness_in"].values())), np.mean(list(c["closeness_out"].values()))]
        np.testing.assert_allclose(chance.measure(a, b, w, 12, vertices="active")[:3], want, rtol=1e-6)
        self.assertEqual(chance.measure(np.array([0]), np.array([1]), np.array([.5]), 12, vertices="active")[0], 0)
        with self.assertRaises(ValueError):
            chance.measure(a, b, w, 12, vertices="some")

    def test_edges_per_active_vertex(self):
        raw = pd.DataFrame({"active_nodes": [20., 0.], "num_edges": [80., 0.]})
        none = pd.DataFrame(index=raw.index)
        self.assertEqual(list(size_free(raw, 40, none).edges_per_node), [2, 0])
        out = size_free(raw, 40, none, "active")
        self.assertEqual((list(out.edges_per_node), list(out.node_fraction)), ([4, 0], [.5, 0]))

    def test_saved_metrics_are_refused_for_active(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            load(folder, [], vertices="active")


class ActiveHubTests(unittest.TestCase):
    types = np.repeat(["a", "b"], 10)

    def test_same_result_when_all_are_active(self):
        hub = np.random.default_rng(0).random((12, 20)) < .2
        args = self.types, [(0, 5), (6, 11)], ["Start", "Fall"]
        old, new = (hubs.between(hub, *args, np.random.default_rng(1), **k) for k in ({}, {"on": np.ones(hub.shape, bool)}))
        self.assertEqual(old, new)
        for x, y in zip(hubs.final(hub, self.types), hubs.final(hub, self.types, np.ones(hub.shape, bool))):
            np.testing.assert_array_equal(x, y)

    def test_hubs_move_only_to_active_components_of_their_type(self):
        rng = np.random.default_rng(0)
        on = rng.random((30, 20)) < .6
        hub = on & (rng.random(on.shape) < .4)
        for _ in range(20):
            out = hubs.moved(hub, self.types, rng, on)
            self.assertFalse((out & ~on).any())
            for t in "ab":
                np.testing.assert_array_equal(out[:, self.types == t].sum(1), hub[:, self.types == t].sum(1))

    def test_final_chance_counts_active_components(self):
        hub = np.zeros((20, 20), bool)
        hub[:, 0] = True
        on = np.ones((20, 20), bool)
        on[:, 5:10] = False
        self.assertAlmostEqual(hubs.final(hub, self.types, on)[1][0], 1 / 5)

    def test_present_follows_members(self):
        rows = pd.DataFrame(dict(step=[0, 0, 1, 1], component=["y", "x", "y", "x"], value=[1., np.nan, 2., 3.]))
        np.testing.assert_array_equal(hubs.present(rows, [0, 1]), [[False, True], [True, True]])

    def test_zero_is_never_a_hub(self):
        few = pd.Series([0.] * 10 + [3.] + [0.] * 9)
        self.assertEqual(len(hub_set(few, ELBOW_QUANTILE)), 2)  # the elbow is the first 0
        self.assertEqual(hub_set(few, ELBOW_QUANTILE, positive=True), {10})
        self.assertEqual(hub_set(pd.Series([0.] * 9), ELBOW_QUANTILE, positive=True), set())
        many = pd.Series(np.random.default_rng(0).random(30) ** 4 + .1)
        for q in (ELBOW_QUANTILE, .95):
            self.assertEqual(hub_set(many, q), hub_set(many, q, positive=True))
        self.assertEqual(hub_set(few, .95), hub_set(few, .95, positive=True))

    def test_checkpoints_without_hubs_are_missing(self):
        hub = np.zeros((20, 20), bool)
        hub[5:, 0] = True
        found, expected, number = hubs.final(hub, self.types, np.ones(hub.shape, bool))
        self.assertTrue(np.isnan(found[:5]).all() and np.isnan(expected[:5]).all())
        self.assertEqual((list(found[5:]), number), ([1] * 15, 1))
        self.assertEqual(hubs.final(hub, self.types)[0][0], 0)  # over all vertices as before

    def test_betweenness_hubs_are_left_out_over_active_vertices(self):
        for name in ("hub churn: betweenness", "hub comp: betweenness/mlp.post"):
            self.assertEqual((left_out(name), left_out(name, "active")), (False, True))
        for name in ("betweenness (mean)", "hub churn: pagerank", "hub comp: pagerank/mlp.post"):
            self.assertFalse(left_out(name, "active"))


if __name__ == "__main__":
    unittest.main()
