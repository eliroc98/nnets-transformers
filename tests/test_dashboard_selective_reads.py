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
            "checkpoints": {"trajectory_id": ["a"], "step": [0]},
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
                    "graph": {"edges_threshold": .7}}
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

    def test_checksum_before_first_read(self):
        (self.export / "components.parquet").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum failed"):
            self.repo.metrics(self.eid, "a")
