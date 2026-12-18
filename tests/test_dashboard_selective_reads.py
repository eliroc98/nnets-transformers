"""Small Parquet-only regression cases for dashboard queries."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nnets_transformer.dashboard.repository import Repository


class SelectiveReads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.export = self.root / "full" / "pythia-14m" / "ioi"
        self.export.mkdir(parents=True)
        tables = {
            "checkpoints": {"trajectory_id": ["a", "a", "b"], "step": [0, 0, 0],
                            "threshold": [.3, .7, .5]},
            "components": {"trajectory_id": ["a", "a", "b"], "metric": ["x", "y", "z"],
                           "component": ["one", "two", "three"], "step": [0, 1, 0]},
            "edges": {"trajectory_id": ["a"] * 3, "threshold": [.7] * 3,
                      "step": [0, 0, 1], "similarity": [.3, .5, .2]},
        }
        files = {}
        for name, columns in tables.items():
            path = self.export / f"{name}.parquet"
            pq.write_table(pa.table(columns), path, row_group_size=1)
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {"schema_version": "normalized-experiment-v1", "state": "completed",
                    "files": files, "tables": {n: f"{n}.parquet" for n in tables},
                    "graph": {"edges_threshold": .7}, "sources": [{"run_id": "example"}]}
        (self.export / "manifest.json").write_text(json.dumps(manifest))
        self.repo = Repository([self.root])
        self.eid = next(iter(self.repo.catalog))

    def test_selectors_and_filtered_reads(self):
        with patch.object(self.repo, "_table_path", side_effect=AssertionError):
            self.assertEqual(self.repo.identify(self.eid), ("full", "pythia-14m", "ioi"))
        with patch.object(self.repo, "table", side_effect=AssertionError):
            self.assertEqual(self.repo.metrics(self.eid, "a"), ["x", "y"])
            with patch.object(self.repo, "_scanner", side_effect=AssertionError):
                self.assertEqual(self.repo.metrics(self.eid, "a"), ["x", "y"])
            rows = self.repo.select(self.eid, "edges", "a", columns=["similarity"], threshold=.5, step=[0])
            self.assertEqual(rows.to_dict("list"), {"similarity": [.3]})
            self.assertEqual(self.repo.choices(self.eid, "behavior", "a", "units"), [])

    def test_plot_menus_on_overview(self):
        from nnets_transformer.dashboard.app import create_app

        app = create_app(self.repo, {})
        key = next(k for k in app.callback_map if "threshold.options" in k)
        outputs = [{"id": output.component_id, "property": output.component_property}
                   for output in app.callback_map[key]["output"]]
        self.assertEqual({o["id"] for o in outputs}, {"threshold", "metric"})
        client = app.server.test_client()
        for trajectory, saved, thresholds, metrics, selected in [
            ("a", {}, [.3, .7], ["x", "y"], (.7, "x")),
            ("a", {"threshold": .3, "metric": "y"}, [.3, .7], ["x", "y"], (.3, "y")),
            ("b", {"threshold": .7, "metric": "x"}, [.5], ["z"], (.5, "z")),
        ]:
            response = client.post("/_dash-update-component", json={
                "output": key, "outputs": outputs, "changedPropIds": ["trajectory.data"],
                "inputs": [{"id": "trajectory", "property": "data", "value": trajectory},
                           {"id": "requested-view", "property": "data", "value": {"state": saved}}],
                "state": [{"id": "export", "property": "value", "value": self.eid}]})
            self.assertEqual(response.status_code, 200)
            result = response.get_json()["response"]
            for name, options, value in zip(("threshold", "metric"), (thresholds, metrics), selected):
                self.assertEqual(result[name]["options"], [{"label": str(v), "value": v} for v in options])
                self.assertEqual(result[name]["value"], value)

    def test_plot_groups_match_full_table_reads(self):
        from nnets_transformer.dashboard.index import build_index, build_plot_groups, plot_directory

        calls = [
            ("components", "a", {"metric": "x"}, None),
            ("components", "a", {"metric": "y", "step": [1]}, ["component", "step", "metric"]),
            ("components", "a", {}, ["component", "metric"]),
            ("components", "b", {"metric": "z"}, None),
            ("edges", "a", {"threshold": .5, "step": [0]}, ["similarity"]),
        ]
        # Capture the results served straight from the full tables (no plot directory yet).
        baseline = [self.repo.select(self.eid, name, tid, columns=cols, **eq).to_dict("list")
                    for name, tid, eq, cols in calls]

        build_index(self.repo, self.eid)
        build_plot_groups(self.repo, self.eid)
        self.assertTrue(plot_directory(self.repo.entry(self.eid)).is_dir())
        self.repo.entry(self.eid).pop("_plot_hashes", None)

        # The same queries must now be answered from the partitioned groups, byte-for-byte.
        for (name, tid, eq, cols), want in zip(calls, baseline):
            got = self.repo.select(self.eid, name, tid, columns=cols, **eq).to_dict("list")
            self.assertEqual(got, want, msg=f"{name} {tid} {eq}")
            if name == "components":
                self.assertIsNotNone(self.repo._plot_files(self.eid, name, tid, eq.get("metric")))

    def test_catalog_keeps_sources_on_disk_until_export(self):
        self.assertNotIn("sources", self.repo.entry(self.eid)["manifest"])
        self.assertEqual(self.repo.sources(self.eid), [{"run_id": "example"}])
        with (self.export / "manifest.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            self.repo.sources(self.eid)

    def test_checksum_before_first_read(self):
        (self.export / "components.parquet").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum failed"):
            self.repo.metrics(self.eid, "a")
