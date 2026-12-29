"""The selected behavioral score type reaches every RQ reader (torch-free)."""
import unittest
from unittest import mock

import pandas as pd

from nnets_transformer.dashboard import figures, rq


class _Repo:
    def __init__(self, frame):
        self.frame = frame

    def select(self, export_id, table, trajectory_id, **filters):
        return self.frame


class SelectedScoreTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"step": [0, 1, 2], "oriented_clean_score": [-1., 0., 3.],
                                   "clean_normp": [.2, .5, .9], "clean_accuracy": [0., .5, 1.]})

    def test_capability_column_replaces_margin(self):
        tf = rq._features(_Repo(self.frame), "e", "t", .5, "normp")
        self.assertEqual(list(tf.oriented_clean_score), [.2, .5, .9])

    def test_missing_score_is_undefined_not_the_margin(self):
        tf = rq._features(_Repo(self.frame.drop(columns=["clean_normp"])), "e", "t", .5, "normp")
        self.assertTrue(tf.oriented_clean_score.isna().all())

    def test_precomputed_hmm_regimes_follow_the_score(self):
        precomputed = {"behavioral score": {0: 0, 1: 0, 2: 0}, "capability: P(correct)": {0: 1, 1: 1, 2: 2}}
        steps = [0, 1, 2]
        self.assertEqual(rq._labels_for("behavioral score", [0, 0, 0], steps, "hmm", 3, precomputed, "normp"),
                         [1, 1, 2])
        self.assertEqual(rq._labels_for("behavioral score", [0, 0, 0], steps, "hmm", 3, precomputed, "margin"),
                         [0, 0, 0])


class _GridRepo:
    """Three exports: one with the capability columns, one without, one with no rows at this threshold."""
    def __init__(self, frames):
        self.frames = frames

    def available(self, export_id, name):
        return True

    def select(self, export_id, table, trajectory_id, **filters):
        return self.frames[export_id]


class ScoreBannerTest(unittest.TestCase):
    def setUp(self):
        full = pd.DataFrame({"step": [0, 1], "oriented_clean_score": [0., 1.], "clean_normp": [.4, .6]})
        self.repo = _GridRepo({"new": full, "old": full.drop(columns=["clean_normp"]), "gap": full.iloc[:0]})
        grid = pd.DataFrame({"export_id": ["new", "old", "gap"], "task": ["ioi", "ioi", "sva"],
                             "model": ["pythia-1.4b", "pythia-70m", "pythia-70m"]})
        patches = (mock.patch.object(rq, "latest_full_exports", return_value=grid),
                   mock.patch.object(rq, "_representative_trajectory",
                                     side_effect=lambda repo, eid, replacement: None if eid == "gap" else "t"))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_banner_names_settings_left_out(self):
        missing = rq.missing_data(self.repo, "old", "t", .5, "zero", "normp")
        self.assertTrue(missing["selected"])
        self.assertEqual(missing["score"], [("ioi", "pythia-70m")])
        self.assertEqual(missing["replacement"], [("sva", "pythia-70m")])
        text = " ".join(p.children for p in figures.missing_banner(missing, "zero", "P(correct)").children)
        self.assertIn("selected setting has no P(correct)", text)
        self.assertIn("1 of 3 grid settings have no replacement zero and are not plotted", text)
        self.assertIn("pythia-70m (ioi)", text)

    def test_no_banner_when_nothing_is_missing(self):
        missing = {"selected": False, "replacement": [], "score": [], "settings": [("ioi", "pythia-70m")]}
        self.assertIsNone(figures.missing_banner(missing, "zero", "margin"))


class NoSubstitutionTest(unittest.TestCase):
    """Missing data stays missing: nothing else is plotted in its place."""
    def test_missing_replacement_is_not_replaced(self):
        repo = mock.Mock()
        repo.trajectories.return_value = pd.DataFrame({"trajectory_id": ["t"], "replacement_condition": ["zero"]})
        self.assertEqual(rq._representative_trajectory(repo, "e", "zero"), "t")
        self.assertIsNone(rq._representative_trajectory(repo, "e", "donor"))

    def test_constant_series_correlation_is_undefined(self):
        cc = rq._cross_correlation([1.] * 8, [0, 1, 0, 2, 1, 3, 2, 5.], 2, "difference")
        self.assertTrue(all(v != v for v in cc["values"]))

    def test_phase_labels_skip_undefined_steps(self):
        nan = float("nan")
        labels = rq.phase_labels([nan, *[0.] * 10, *[9.] * 10], "pelt_l2")
        self.assertIsNone(labels[0])
        self.assertNotIn(None, labels[1:])
        self.assertEqual(rq.phase_labels([nan] * 6), [None] * 6)
        self.assertIsNone(rq.joint_phase_labels([[nan, 1.], *[[0., 0.]] * 8])[0])

    def test_universal_cut_counts_duplicates_once_and_spans_gaps(self):
        import numpy as np
        rng = np.random.default_rng(0)
        edges = np.concatenate([np.zeros(30), np.ones(30)]) * 100 + rng.normal(size=60)
        churn = edges / 1e4
        churn[[0, 10]] = np.nan  # undefined at the start and inside the first phase
        signals = {"num_edges": edges, "density": edges / 500, "hub churn: pagerank": churn}
        with mock.patch.object(rq, "all_signals", return_value=(list(range(60)), signals)):
            out = rq.universal_phases(None, "e", "t", .7)
        self.assertEqual(out["n_fit"], 2)  # density is edges over a constant
        self.assertEqual([(p["start_index"], p["end_index"]) for p in out["phases"]], [(1, 29), (30, 59)])
        self.assertEqual([(c["index"], c["n"], c["total"]) for c in out["consensus"]], [(30, 2, 2)])

    def test_outdated_stored_regimes_are_not_read(self):
        row = {"signal": ["num_edges"], "steps": [[0, 1]], "states": [[0, 1]]}
        repo = mock.Mock()
        repo.available.return_value = True
        repo.select.return_value = pd.DataFrame(row)
        self.assertIsNone(rq.hmm_regime_lookup(repo, "e", "t", .7, 2))
        repo.select.return_value = pd.DataFrame({**row, "version": [rq.ts.HMM_VERSION]})
        self.assertEqual(rq.hmm_regime_lookup(repo, "e", "t", .7, 2), {"num_edges": {0: 0, 1: 1}})

    def test_absent_signal_gives_no_phase_plot(self):
        with mock.patch.object(rq, "all_signals", return_value=([0, 1], {"density": [1., 2.]})):
            self.assertIsNone(rq.phase_detail(None, "e", "t", .5, "behavioral score"))

    def test_undefined_churn_is_left_out_of_the_grid(self):
        import numpy as np
        rng = np.random.default_rng(1)
        score, churn = rng.normal(size=(2, 30))
        churn[:3] = np.nan
        grid = pd.DataFrame({"export_id": ["e"], "task": ["ioi"], "model": ["pythia-70m"]})
        features = pd.DataFrame({"step": range(30), "oriented_clean_score": score})
        for series, present in ((pd.Series(churn), True), (pd.Series([np.nan] * 30), False)):
            with mock.patch.object(rq, "latest_full_exports", return_value=grid), \
                    mock.patch.object(rq, "_representative_trajectory", return_value="t"), \
                    mock.patch.object(rq, "_features", return_value=features):
                out = rq._series_grid(None, .5, "zero", lambda *_: {"pagerank": series})
            self.assertEqual(bool(out["cells"]), present)
            if present:
                expected = np.corrcoef(np.diff(churn[3:]), np.diff(score[3:]))[0, 1]
                self.assertAlmostEqual(out["cells"][("ioi", "pythia-70m", "pagerank")]["lag0"], expected)


if __name__ == "__main__":
    unittest.main()
