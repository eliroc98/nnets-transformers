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
        self.assertEqual(tf.score_used.iloc[0], "normp")

    def test_missing_capability_column_falls_back_to_margin_and_says_so(self):
        tf = rq._features(_Repo(self.frame.drop(columns=["clean_normp"])), "e", "t", .5, "normp")
        self.assertEqual(list(tf.oriented_clean_score), [-1., 0., 3.])
        self.assertEqual(tf.score_used.iloc[0], "margin")

    def test_precomputed_hmm_regimes_follow_the_score_used(self):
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
                   mock.patch.object(rq, "_representative_trajectory", return_value="t"))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_fallbacks_name_settings_using_the_margin(self):
        fallbacks = rq.score_fallbacks(self.repo, "old", "t", .5, "zero", "normp")
        self.assertTrue(fallbacks["selected"])
        self.assertEqual(fallbacks["grid"], [("ioi", "pythia-70m")])
        # A setting with no rows at this threshold is absent from the grids, so it is not counted.
        self.assertEqual(fallbacks["settings"], [("ioi", "pythia-1.4b"), ("ioi", "pythia-70m")])
        banner = figures.score_banner(fallbacks, "P(correct)")
        text = " ".join(p.children for p in banner.children)
        self.assertIn("selected setting has no P(correct)", text)
        self.assertIn("1 of 2 grid settings", text)
        self.assertIn("pythia-70m (all tasks)", text)

    def test_no_banner_when_every_setting_has_the_score(self):
        fallbacks = rq.score_fallbacks(self.repo, "new", "t", .5, "zero", "margin")
        self.assertIsNone(figures.score_banner(fallbacks, "margin"))


if __name__ == "__main__":
    unittest.main()
