import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from nnets_transformer.analysis.graphs import centralities
from nnets_transformer.phases.chance import METRICS, allowed, measure
from nnets_transformer.phases.graph import KINDS
from nnets_transformer.phases.changes import changes
from nnets_transformer.phases.graph_page import summary
from nnets_transformer.phases.between_page import common, counted, drivers, flat, majority, progression, transitions, wording
from nnets_transformer.phases.between import checkpoints, tables
from nnets_transformer.phases import graph_page
from nnets_transformer.phases.graph import against_nearby, aligned, by_gap, compare, dip, distributions, groups, kinds, overlap, shape, size_free, spread, wasserstein


class Graph(unittest.TestCase):
    def test_size_free(self):
        raw = pd.DataFrame({"active_nodes": [20, 40], "num_edges": [80, 120], "pagerank (median)": [.1, .2]})
        out = size_free(raw, 40, pd.DataFrame({"pagerank (median)": [.2, 0.]}))
        self.assertEqual(out.to_numpy().tolist(), [[.5, 2, .5], [1, 3, 0]])
        self.assertEqual([graph_page.label(c) for c in out], ["Active share of nodes", "Edges per node", "PageRank / chance, median"])

    def test_measure_agrees_with_networkx(self):
        names = ["hook_embed"] + [f"blocks.{layer}.{site}" for layer in range(3) for site in (
            "attn.hook_q", "attn.hook_k", "attn.hook_v", "attn.hook_rot_q", "attn.hook_rot_k", "attn.hook_z", "mlp.hook_post")]
        try:
            nodes, a, b = allowed(names)
        except ValueError as error:
            self.fail(str(error))
        rng = np.random.default_rng(0)
        at = rng.choice(len(a), 50, replace=False)
        w, graph = rng.gamma(2, .2, 50), nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from((nodes[i], nodes[j], dict(weight=v, distance=1 / (v + 1e-8))) for i, j, v in zip(a[at], b[at], w))
        real = {k: np.array([v[n] for n in nodes]) for k, v in centralities(graph).items()}
        expected = [getattr(np, m[:-1].split(" (")[1])(real[m.split(" (")[0]]) for m in METRICS]
        np.testing.assert_allclose(measure(a[at], b[at], w, len(nodes)), expected, rtol=1e-3)

    def test_overlap(self):
        a = np.arange(5.)[:, None]
        self.assertEqual([overlap(a, a + 10)[0], overlap(a, a - 10)[0], overlap(a, a)[0]], [1, -1, 0])

    def test_spread_ignores_the_trend(self):
        self.assertAlmostEqual(spread(np.arange(20.)[:, None])[0], 0)

    def test_every_checkpoint_is_in_one_phase(self):
        rows = distributions(np.random.default_rng(0).normal(size=(40, 2)), [(0, 10), (10, 25), (25, 39)])
        self.assertEqual([r["checkpoints"] for r in rows], [10, 15, 15])

    def test_short_phases_are_not_compared(self):
        x = np.random.default_rng(0).normal(size=(40, 1))
        self.assertIsNone(compare(x, (0, 4), (4, 39), np.ones(1)))
        self.assertTrue(np.isnan(compare(x, (0, 6), (6, 39), np.ones(1))["spread"][0]))

    def test_phases_line_up_on_the_main_rise(self):
        score = np.r_[np.zeros(10), np.linspace(0, 1, 5), np.ones(25)]
        out = aligned(score, [(0, 10), (10, 15), (15, 30), (30, 39)])
        self.assertEqual(out["across the main rise"], ((0, 10), (15, 30)))
        self.assertEqual(out["after it, to the end"], ((15, 30), (30, 39)))

    def test_kinds(self):
        noise = np.random.default_rng(0).normal(size=80) * .002
        score = np.r_[np.linspace(0, .03, 10), np.linspace(.1, .8, 5), np.linspace(.8, 1, 35), np.full(30, 1.)] + noise
        self.assertEqual(kinds(score, [(0, 9), (9, 14), (14, 49), (49, 79)]), ["Start", "Fast rise", "Slow rise", "Plateau"])
        self.assertEqual(kinds(1 - score, [(0, 9), (9, 14), (14, 49), (49, 79)])[1:], ["Fall", "Fall", "Plateau"])
        self.assertEqual(kinds(np.linspace(0, 1, 80) + noise, [(0, 40), (40, 79)])[0], "Unclear start")
        dip = np.r_[np.linspace(.5, .3, 16), np.linspace(.35, .6, 5), np.full(40, .6)] + noise[:61]
        self.assertEqual(kinds(dip, [(0, 15), (15, 20), (20, 60)]), ["Unclear start", "Fast rise", "Plateau"])
        fall = np.r_[np.full(12, .5), np.linspace(.47, .37, 4), np.linspace(.365, .31, 18), np.full(46, .31)] + noise
        self.assertEqual(kinds(fall, [(0, 11), (11, 33), (33, 79)]), ["Start", "Fall", "Plateau"])
        self.assertEqual(kinds(noise, [(0, 40), (40, 79)]), ["Start", "Plateau"])

    def test_slowing_drift_is_not_special_but_a_step_is(self):
        t, rng = np.arange(150), np.random.default_rng(0)
        drift = np.log1p(t)[:, None] * 5 + rng.normal(size=(150, 60))
        run = lambda x: against_nearby(x, t * 1000, (30, 60), (60, 149))["level"].mean()
        self.assertLess(abs(run(drift) - .5), .1)
        self.assertGreater(run(drift + 20 * (t >= 60)[:, None]), .9)

    def test_dip(self):
        score = np.r_[np.full(11, .5), .3, .6, .8, np.full(30, .9)]
        phases, labels = [(0, 11), (11, 14), (14, 43)], ["Start", "Fast rise", "Plateau"]
        self.assertEqual(dip(score, phases, labels), 11)
        score[8:12] = .3
        self.assertIsNone(dip(score, phases, labels))
        score[8:12] = .5
        self.assertIsNone(dip(score, phases, labels))

    def test_groups(self):
        rng, tasks, sizes = np.random.default_rng(1), np.repeat(list("abcde"), 6), np.tile(range(6), 5)
        out = groups(np.corrcoef(rng.normal(size=(6, 40))[sizes] + rng.normal(size=(30, 40)) * .5), tasks, sizes, draws=200)
        self.assertGreater(out["same_size"], out["same_task"] + .3)
        self.assertLess(out["p_size"], .02)
        self.assertGreater(out["p_task"], .02)

    def test_by_gap(self):
        millions, tasks = np.repeat([14, 70, 1000, 12000], 5), np.tile(list("abcde"), 4)
        size = np.log(millions)
        apart = np.abs(size[:, None] - size[None]) + .5 * (tasks[:, None] != tasks[None])
        out = {(v["same_task"], v["gap"]): v for v in by_gap(apart, tasks, millions, draws=50)}
        self.assertNotIn((True, "same"), out)
        self.assertAlmostEqual(out[False, "same"]["distance"], .5)
        self.assertAlmostEqual(out[False, "over 50x"]["distance"] - out[True, "over 50x"]["distance"], .5)
        self.assertEqual(sum(v["pairs"] for v in out.values()), 190)

    def test_between_kinds(self):
        rng, metrics, names = np.random.default_rng(0), {}, ["num_edges", "active_nodes"]
        phases, labels = [(0, 40), (40, 80), (80, 119)], ["Start", "Slow rise", "Plateau"]
        for size, m in enumerate(("m1", "m2", "m3")):
            for t in "abc":
                metrics[t, m] = rng.normal(size=(120, 2)) + 5 * size + np.r_[np.zeros(40), np.full(80, 3)][:, None]
        every = lambda v: {k: v for k in metrics}
        table, places, _ = tables(metrics, names, every(phases), every(labels), every(np.arange(120)), np.ones(2), draws=20)
        single = table[table.group.isin(names)].groupby(["over", "model", "task", "a", "b"])[["distance", "extra", "shift"]].mean()
        table = table[table.group == "All metrics"].set_index(["over", "model", "task", "a", "b"]).sort_index()
        self.assertEqual((len(places), len(table)), (27, (9 + 3 + 3 + 1) * 25))
        for c in ("distance", "extra"):  # single metrics average to the number for all
            np.testing.assert_allclose(single[c], table[c].reindex(single.index), atol=1e-9)
        self.assertAlmostEqual(single["shift"]["tasks", "m1", "", "Start", "Plateau"], 3, delta=.3)
        for where, near in ((("tasks", "m1", ""), .25), (("none", "m2", "b"), .4)):  # halves of a phase are noisier
            d = table.loc[where]
            self.assertAlmostEqual(d.extra["Start", "Plateau"], 3 - d.distance["Start", "Start"], delta=.5)
            self.assertLess(abs(d.extra["Slow rise", "Plateau"]), near)
            self.assertAlmostEqual(d.swapped["Start", "Plateau"], d.extra["Start", "Plateau"], delta=.4)
            self.assertTrue(np.isnan(d.distance["Fall", "Fall"]))
        self.assertAlmostEqual(table.distance["sizes", "", "a", "Start", "Start"], 20 / 3, delta=.4)  # sizes are 5, 5 and 10 apart
        self.assertAlmostEqual(table.distance["both", "", "", "Start", "Start"], (27 * 20 / 3 + 9 * .25) / 36, delta=.4)
        self.assertEqual([table.pairs[w] for w in (("tasks", "m1", "", "Start", "Start"), ("tasks", "m1", "", "Start", "Plateau"), ("both", "", "", "Start", "Start"))], [3, 6, 36])

    def test_a_short_phase_only_empties_its_own_cell(self):
        x = {("a", "m"): np.random.default_rng(0).normal(size=(60, 1))}
        table = tables(x, ["num_edges"], {("a", "m"): [(0, 30), (30, 32), (32, 59)]}, {("a", "m"): ["Start", "Fast rise", "Plateau"]}, {("a", "m"): np.arange(60)}, np.ones(1), draws=2)[0]
        d = table[(table.over == "none") & (table.group == "All metrics")].set_index(["a", "b"])
        self.assertTrue(np.isnan(d.distance["Fast rise", "Fast rise"]) and np.isnan(d.extra["Start", "Fast rise"]))
        self.assertTrue(np.isfinite(d.distance["Start", "Fast rise"]) and np.isfinite(d.extra["Start", "Plateau"]))

    def test_flat_metrics_can_be_left_out(self):
        values = pd.DataFrame(dict(num_edges=np.arange(10.), active_nodes=[0.] * 6 + [1, 2, 3, 4]))
        self.assertEqual(flat(values).round(1).to_dict(), dict(num_edges=.1, active_nodes=.6))
        rows = [dict(group=g, a=a, b=b, distance=.1, extra=.1, low=.0, high=.2, swapped=.1, shift=1.) for g in values for a in KINDS for b in KINDS]
        phases = pd.DataFrame(dict(task="t", model=[f"m{i // 3}" for i in range(33)], phase=[1, 2, 3] * 11, kind=["Start", "Fall", "Plateau"] * 11))
        steps = progression(phases)
        self.assertEqual((steps[0], steps[1][:2]), ({("Start", "Fall"): 11, ("Fall", "Plateau"): 11}, [("Start", "Fall"), ("Fall", "Plateau")]))  # in the direction it happens
        self.assertEqual([len(v.x) for v in drivers(pd.DataFrame(rows), 1, "all", {}, flat(values), steps).data], [5, 2, 8])
        shown = {s: len(drivers(pd.DataFrame(rows), 1, s, {}, flat(values), steps).data[0].y) for s in ("alike", "moving")}
        self.assertEqual(shown, dict(alike=2, moving=1))
        jump = [dict(r, extra=.1 + (.2 if r["group"] == "num_edges" else 0) if (r["a"], r["b"]) in steps[1][:2] else (5 if r["group"] == "active_nodes" else .1)) for r in rows]
        top = [drivers(pd.DataFrame(jump), 1, "apart", {}, flat(values), s).data[0].y[0] for s in (steps, ({}, steps[1]))]
        self.assertEqual(top, [wording("num_edges"), wording("active_nodes")])  # rare jumps decide only if there is no usual step

    def test_changes_are_counted_per_step(self):
        phases = pd.DataFrame(dict(task="t", model=[f"m{i // 2}" for i in range(8)], phase=[1, 2] * 4, kind=["Start", "Plateau"] * 4))
        rows = [dict(task="t", model=f"m{i}", phase=2, metric=m, level=v, p_level=.01, spread=0., p_spread=np.nan if i else .5, drift=0., p_drift=np.nan)
                for m, ways in dict(edges_per_node=[1, 1, 1, -1], node_fraction=[0, 0, 0, 0]).items() for i, v in enumerate(ways)]
        moves = transitions(pd.DataFrame(rows), phases)
        self.assertEqual(counted(moves, "level").loc[("Start", "Plateau", "edges_per_node")].tolist(), [3, 1, 4])
        self.assertEqual(counted(moves, "spread").of.tolist(), [1, 1])  # phases that are too short do not count
        figure, left = common(moves, "level", False, {("Start", "Plateau"): 12}, {}, {})
        self.assertEqual((left, figure.data[0].text[1][0], figure.data[0].z[1][0]), (1, "↑3 ↓1", .5))
        self.assertEqual(common(moves, "drift", True, {}, {}, {}), (None, 0))

    def test_clear_changes(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 5))
        x[60:, 1] += 4
        x[60:, 2] *= 5
        x[60:, 3] += np.linspace(-6, 6, 60)
        x[:, 4] = 0
        x[57:60, 1] += 8
        first = changes(x, [(0, 60), (60, 119)])[0]
        self.assertEqual([first[k].astype(int).tolist() for k in ("level", "spread", "drift")], [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
        short = changes(x, [(0, 57), (57, 60), (60, 119)])
        self.assertEqual((short[0]["level"][1], short[0]["spread"][2], short[0]["drift"][3]), (1, 0, 0))  # 3 checkpoints: only the level

    def test_related_checkpoints_are_not_clear_changes(self):
        rng, x = np.random.default_rng(1), np.zeros((150, 400))
        for i in range(1, 150):
            x[i] = .8 * x[i - 1] + rng.normal(size=400)
        self.assertLess(np.mean([(c[k] != 0).mean() for c in changes(x, [(0, 11), (11, 15), (15, 60), (60, 149)]) for k in ("level", "spread", "drift")]), .01)

    def test_every_change_has_a_name(self):
        names = ["node_fraction", "edges_per_node", "hub churn: in_strength", "hub comp: pagerank/mlp.post", "hub comp: betweenness/mlp.post",
                 *(f"{c} / chance (median)" for c in ("betweenness", "closeness_in", "closeness_out", "in_strength", "out_strength", "pagerank"))]
        d = pd.DataFrame(dict(level=1., spread=-1., drift=0.), index=names)
        says = {}
        for verb, items, _ in summary(d):
            says.setdefault(verb, []).extend(items)
        self.assertEqual((says["Densifies"], says["Hubs reshuffle"], says["MLPs take over"]), (["edges per node"], ["in-strength"], ["PageRank", "betweenness"]))
        self.assertIn("MLPs (PageRank, betweenness)", says["Steadier"])
        self.assertEqual(says["Evens out"], ["in-strength (median)", "out-strength (median)", "PageRank (median)"])

    def test_path_takes_the_colour_of_the_majority(self):
        kinds = pd.DataFrame(dict(step=[0, 0, 0, 1, 1, 1, 2, 2, 2], kind=["Start"] * 5 + ["Fast rise"] + ["Fast rise", "Fast rise", "Start"]))
        self.assertEqual(majority(kinds, [0, 1, 2], False), [("Start", 1), ("Start", 2 / 3), ("Fast rise", 2 / 3)])
        one = pd.DataFrame(dict(step=range(7), kind=["Start"] * 3 + ["Fast rise"] * 4))
        self.assertEqual([k for k, _ in majority(one, range(7), True)], ["Start"] * 3 + ["Fast rise"] * 4)

    def test_checkpoints_ignore_the_phase(self):
        rng = np.random.default_rng(0)
        metrics = {(t, "m"): np.c_[rng.normal(size=(30, 2)), np.ones(30)] for t in "ab"}
        steps, runs = dict.fromkeys(metrics, np.arange(30)), []
        for phases, labels in (([(0, 10), (15, 29)], ["Start", "Plateau"]), ([(0, 29)], ["Fall"])):
            runs.append(checkpoints(metrics, ["x", "y", "z"], dict.fromkeys(metrics, phases), dict.fromkeys(metrics, labels), steps, count=2))
        np.testing.assert_allclose(runs[0][0][["c1", "c2"]], runs[1][0][["c1", "c2"]])
        self.assertEqual(runs[0][0].kind.value_counts().to_dict(), {"Plateau": 30, "Start": 20, "Transition": 10})
        self.assertAlmostEqual(sum(runs[0][1]), 1)

    def test_wasserstein(self):
        from scipy.stats import wasserstein_distance
        rng = np.random.default_rng(3)
        for n, m in ((3, 130), (20, 4), (50, 50)):
            a, b = rng.normal(size=(n, 2)), rng.normal(1, 3, size=(m, 2))
            ours = wasserstein(shape(a), shape(b))
            for k in range(2):
                self.assertAlmostEqual(ours[k], wasserstein_distance(a[:, k], b[:, k]), delta=.05)

    def test_every_phase_and_transition_is_shaded(self):
        steps = np.arange(30) * 1000
        with tempfile.TemporaryDirectory() as folder:
            pd.DataFrame(dict(edges_per_node=np.arange(30.), step=steps, score=.5, task="ioi", model="m")).to_parquet(Path(folder) / "graph_series.parquet")
            rows = pd.DataFrame(dict(metric="edges_per_node", task="ioi", model="m", phase=[1, 2], kind=["Start", "Slow rise"], first=[0, 15],
                                     end=[10, 29], weak=[False, True], moved=[np.nan, 1.], median=[5., 20.], checkpoints=[10, 15], first_step=[0, 15000], end_step=[10000, 29000]))
            for name in ("phases", "gaps"):
                rows.to_parquet(Path(folder) / f"graph_{name}.parquet")
            pd.DataFrame(dict(metric=["edges_per_node"], task="ioi", model="m", phase=2, level=1., spread=0., drift=0.)).to_parquet(Path(folder) / "graph_changes.parquet")
            (Path(folder) / "graph_similarity.json").write_text(json.dumps({}))
            calls = {}

            class App:
                def callback(self, output, *_):
                    return lambda f: calls.setdefault(output.component_id, f)
            graph_page.build([dict(task="ioi", model="m")], folder, {}, float, {})[2](App())
            page = calls["g-ridges"]("m")
            shapes = page[0].children.figure.layout.shapes
        self.assertIn("Densifies", str(page))
        self.assertEqual(sorted((s.x0, s.x1) for s in shapes), [(0, 10000), (10000, 10000), (10000, 15000), (15000, 15000), (15000, 29000)])


    def test_graph_ahead_of_score(self):
        from nnets_transformer.phases.lead import halfway, halves, moved, progress
        steps, t = np.arange(60) * 100, np.arange(60)
        early, late = np.clip((t - 10) / 10, 0, 1), np.clip((t - 25) / 10, 0, 1)
        series = pd.DataFrame(dict(task="a", model="m", step=steps, score=late, x=early * 3, y=-early, flat=1.))
        table = progress(series)
        np.testing.assert_allclose(table.graph, early, atol=1e-9)
        np.testing.assert_allclose(table.way, late, atol=1e-9)
        phases = pd.DataFrame(dict(task="a", model="m", phase=[1, 2], kind=["Start", "Fast rise"], first=[0, 25]))
        r = halves(table, phases).iloc[0]
        self.assertEqual((r.graph, r.score, r.rise), (1500, 3000, 2500))
        self.assertAlmostEqual(r.graph_at_rise, 1)
        self.assertTrue(np.isnan(moved(np.ones(60))).all())
        self.assertTrue(np.isnan(halfway(np.zeros(60), steps)))
        self.assertTrue(halves(table, phases[phases.kind == "Start"]).empty)

    def test_network_menu_selects_the_folder(self):
        from nnets_transformer.phases.networks import Chosen, available
        with tempfile.TemporaryDirectory() as folder:
            for name in ("zero_0.85", "global-mean_0.85"):
                (Path(folder) / "configurations" / name).mkdir(parents=True)
            (Path(folder) / "configurations/zero_0.85/graph_similarity.json").write_text("{}")
            self.assertEqual(list(available(folder)), ["zero_0.85"])
            chosen, calls = Chosen(folder), []

            class App:
                def callback(self, *where):
                    calls.append(where)
                    return lambda f: calls.append(f)
            chosen.follow(App()).callback("out", "in")(lambda value: (value, str(chosen / "f")))
            self.assertEqual(calls[0][-1].component_id, "network")
            self.assertEqual(calls[1](3, "zero_0.85"), (3, f"{folder}/configurations/zero_0.85/f"))
            self.assertEqual(calls[1](3, "../elsewhere"), (3, f"{folder}/f"))
            self.assertEqual(str(chosen / "f"), f"{folder}/f")


if __name__ == "__main__":
    unittest.main()
