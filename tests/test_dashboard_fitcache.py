"""Disk cache of the all-settings regression fits (no exports, no torch)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import dash  # noqa: F401
    HAVE_DASH = True
except ImportError:
    HAVE_DASH = False


@unittest.skipUnless(HAVE_DASH, "dashboard extras not installed")
class FitCache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "cache"
        self.manifests = (("a", "1"), ("b", "2"))

    def test_round_trip_and_damaged_file(self):
        import numpy as np
        from nnets_transformer.dashboard import fitcache
        path = fitcache.fits_path(self.root, self.manifests, ("margin",), ("ar1",))
        self.assertIsNone(fitcache.load(path))
        fitcache.save(path, {"pooled": {("margin", "ar1"): {"coefs": {"x": np.array([.1, 2.0])}}}, "fits": [{"n": 3}],
                             "contribution_sd": {}})
        loaded = fitcache.load(path)
        self.assertEqual(loaded["pooled"]["margin", "ar1"]["coefs"]["x"].tolist(), [.1, 2.0])
        self.assertEqual([p.name for p in self.root.iterdir()], [path.name])  # no temporary file left
        path.write_bytes(path.read_bytes()[:20])
        self.assertIsNone(fitcache.load(path))

    def test_name_follows_every_input(self):
        from nnets_transformer.dashboard import fitcache
        def name(manifests=self.manifests, scores=("margin",), methods=("ar1",)):
            return fitcache.fits_path(self.root, manifests, scores, methods).name
        names = {name(), name(manifests=(("a", "1"), ("b", "3"))), name(scores=("normp",)), name(methods=("none",))}
        with mock.patch.object(fitcache, "CODE_HASH", "other code"):
            names.add(name())
        self.assertEqual(len(names), 5)
        self.assertEqual(name(), name(manifests=self.manifests[::-1]))

    def test_code_key_covers_the_fitting_code_only(self):
        from nnets_transformer.dashboard import fitcache, rq
        used = fitcache.used_sources(rq.topology_hub_coefficients)
        # Direct and nested helpers and constants, but not the summaries drawn from the fits.
        self.assertTrue({"_join_hub", "_threshold_designs", "predictor_key", "_fit_contributions", "GRAPH_FEATURES",
                         "SIGNIFICANT_T"} <= set(used))
        self.assertFalse({"fit_vs_factors", "topology_trends"} & set(used))
        with mock.patch.object(rq, "SIGNIFICANT_T", 3):
            self.assertNotEqual(fitcache.used_sources(rq.topology_hub_coefficients), used)

    def test_keeps_only_the_most_recent_files(self):
        from nnets_transformer.dashboard import fitcache
        paths = [fitcache.fits_path(self.root, (("a", str(i)),), ("margin",), ("ar1",)) for i in range(5)]
        for i, path in enumerate(paths):
            fitcache.save(path, {"pooled": {}, "fits": [], "contribution_sd": {}})
            os.utime(path, (i + 1, i + 1))
        fitcache.save(paths[4], {"pooled": {}, "fits": [], "contribution_sd": {}})
        self.assertEqual({p.name for p in self.root.iterdir()}, {p.name for p in paths[2:]})


if __name__ == "__main__":
    unittest.main()
