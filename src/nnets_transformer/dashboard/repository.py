"""Read-only, CPU-only queries over normalized experiment exports.

An export is a directory written by `analysis.export.normalize` (or the explicit
legacy importer) with a completed `normalized-experiment-v1` manifest. Files are
checksum-verified before use; results are cached per manifest hash, so a new
artifact version is never served from a stale cache entry.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .index import group_id, plot_directory, read_index

SCHEMA = "normalized-experiment-v1"
TABLES = ("checkpoints", "components", "edges", "behavior", "inventory", "roles",
          "trajectory_features", "trajectory_metric_features", "hub_composition", "hmm_regimes")
# Trajectory identity: the condition keys that define one training-progression series.
TRAJECTORY_FIELDS = ("trajectory_id", "model_id", "training_seed", "task", "replacement", "replacement_condition",
                     "scoring_version", "evaluation_sha256", "dtype", "graph_version", "resolution")


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Repository:
    def __init__(self, roots, cache_entries=32):
        if cache_entries < 1:
            raise ValueError("cache_entries must be positive")
        self.roots = [Path(r) for r in roots]
        self.cache_entries = cache_entries
        self._cache = OrderedDict()
        self._verified = {}
        self._lock = threading.Lock()
        self.catalog = {}
        self.problems = []
        self.refresh(verify_files=False)

    # -- catalog -----------------------------------------------------------
    def refresh(self, verify_files=True):
        """Index completed exports. An explicit refresh also checks all declared file hashes."""
        catalog, problems = {}, []
        for root in self.roots:
            if not root.exists():
                problems.append({"path": str(root), "problem": "artifact root does not exist"})
                continue
            candidates = [root] if (root / "manifest.json").is_file() else sorted(
                p.parent for p in root.rglob("manifest.json") if not any(part.startswith(".") for part in p.relative_to(root).parts))
            for path in candidates:
                try:
                    entry = self._entry(path, root, verify_files)
                except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
                    problems.append({"path": str(path), "problem": str(exc)})
                    continue
                if entry is not None:
                    if entry["id"] in catalog:
                        problems.append({"path": str(path), "problem": f"duplicate export id {entry['id']}"})
                        continue
                    catalog[entry["id"]] = entry
        with self._lock:
            self.catalog, self.problems = catalog, problems
            live = {(e["id"], e["manifest_sha256"]) for e in catalog.values()}
            for key in [k for k in self._cache if k[:2] not in live]:
                del self._cache[key]
        return catalog

    def _entry(self, path, root, verify_files):
        manifest_path = path / "manifest.json"
        contents = manifest_path.read_bytes()
        manifest = json.loads(contents)
        # Source records are needed only when exporting provenance.
        manifest.pop("sources", None)
        if manifest.get("schema_version") != SCHEMA:
            return None
        if manifest.get("state") != "completed":
            raise ValueError("export is not completed")
        sha = hashlib.sha256(contents).hexdigest()
        for name, expected in manifest.get("files", {}).items():
            if Path(name).name != name:
                raise ValueError(f"invalid file name {name!r}")
            file = path / name
            stat = file.stat()
            if verify_files:
                self._verify(file, expected, stat)
        tables = {}
        for name, file in manifest.get("tables", {}).items():
            if file not in manifest.get("files", {}):
                raise ValueError(f"missing checksum for table: {file}")
            tables[name] = path / file
        missing = [name for name in ("checkpoints", "components") if name not in tables]
        if missing:
            raise ValueError(f"missing required tables: {missing}")
        name = str(path.relative_to(root)) if root is not None and path != root else path.name
        return {"id": f"{name.replace('/', '__')}-{sha[:10]}", "name": name, "path": str(path.resolve()), "manifest_sha256": sha,
                "manifest": manifest, "tables": tables, "legacy": bool(manifest.get("legacy", False)),
                "limitations": manifest.get("limitations", [])}

    def sources(self, export_id):
        entry = self.entry(export_id)
        contents = (Path(entry["path"]) / "manifest.json").read_bytes()
        if hashlib.sha256(contents).hexdigest() != entry["manifest_sha256"]:
            raise ValueError("Manifest changed; refresh artifacts before exporting provenance")
        return json.loads(contents).get("sources", [])

    def _verify(self, file, expected, stat):
        key = (str(file.resolve()), stat.st_mtime_ns, stat.st_size)
        if self._verified.get(key) != expected:
            if _sha(file) != expected:
                raise ValueError(f"checksum failed: {file.name}")
            self._verified[key] = expected

    def _table_path(self, entry, name):
        path = entry["tables"].get(name)
        if path is not None:
            self._verify(path, entry["manifest"]["files"][path.name], path.stat())
        return path

    def entry(self, export_id):
        try:
            return self.catalog[export_id]
        except KeyError:
            raise KeyError(f"Unknown or no longer available export: {export_id}") from None

    # -- tables --------------------------------------------------------------
    def table(self, export_id, name):
        entry = self.entry(export_id)
        key = (export_id, entry["manifest_sha256"], name)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        if name not in entry["tables"]:
            frame = pd.DataFrame()
        else:
            frame = pd.read_parquet(self._table_path(entry, name))
        with self._lock:
            self._cache[key] = frame
            while len(self._cache) > self.cache_entries:
                self._cache.popitem(last=False)
        return frame

    def available(self, export_id, name):
        path = self._table_path(self.entry(export_id), name)
        return path is not None and pq.read_metadata(path).num_rows > 0

    def _index(self, export_id):
        entry = self.entry(export_id)
        if "_index" not in entry:
            entry["_index"] = read_index(entry)
        return entry["_index"]

    def trajectories(self, export_id):
        index = self._index(export_id)
        if index is not None:
            return pd.DataFrame(index["trajectories"])
        checkpoints = self.table(export_id, "checkpoints")
        fields = [f for f in TRAJECTORY_FIELDS if f in checkpoints.columns]
        frame = checkpoints[fields].drop_duplicates("trajectory_id").reset_index(drop=True)
        counts = checkpoints.groupby("trajectory_id").step.nunique()
        frame["checkpoints"] = frame.trajectory_id.map(counts)
        return frame

    def identify(self, export_id):
        """Use the full-sweep directory convention, or inspect a single identity row."""
        entry = self.entry(export_id)
        if "_identity" in entry:
            return entry["_identity"]
        parts = Path(entry["name"]).parts
        collection = parts[0]
        if len(parts) == 3 and collection == "full":
            _, model, task = parts
        else:
            model, task = entry["name"], "all"
            with pq.ParquetFile(self._table_path(entry, "checkpoints")) as file:
                columns = [c for c in ("model_id", "task") if c in file.schema_arrow.names]
                if columns:
                    row = next(file.iter_batches(batch_size=1, columns=columns, use_threads=False), None)
                    if row is not None:
                        identity = row.to_pylist()[0]
                        model = str(identity.get("model_id") or model)
                        task = str(identity.get("task") or task)
        entry["_identity"] = (collection, model, task)
        return entry["_identity"]

    def exports_frame(self):
        """One row per export with its (collection, model, task) selectors, for the top-level dropdowns."""
        rows = [{"export_id": eid, "collection": c, "model": m, "task": t, "legacy": e["legacy"]}
                for eid, e in self.catalog.items() for (c, m, t) in [self.identify(eid)]]
        return pd.DataFrame(rows, columns=["export_id", "collection", "model", "task", "legacy"])

    def _scanner(self, path, columns, predicate):
        return ds.dataset(path, format="parquet").scanner(
            columns=columns, filter=predicate, batch_size=8192, batch_readahead=1,
            fragment_readahead=1, use_threads=False)

    def _plot_files(self, export_id, name, trajectory_id, metric):
        if name not in {"components", "edges"}:
            return None
        entry = self.entry(export_id)
        directory = plot_directory(entry)
        if not directory.is_dir():
            return None
        if "_plot_hashes" not in entry:
            entry["_plot_hashes"] = json.loads((directory / "files.json").read_bytes())
        if name == "edges":
            groups = [[trajectory_id]]
        else:
            metrics = [metric] if metric is not None else self.metrics(export_id, trajectory_id)
            groups = [[trajectory_id, m] for m in metrics]
        paths = []
        for group in groups:
            relative = f"{name}/{group_id(group)}/part-0.parquet"
            expected = entry["_plot_hashes"].get(relative)
            if expected is not None:
                path = directory / relative
                self._verify(path, expected, path.stat())
                paths.append(str(path))
        return paths

    def select(self, export_id, name, trajectory_id, columns=None, **equal):
        """Apply trajectory and plot filters in Arrow before materializing pandas rows."""
        entry = self.entry(export_id)
        path = self._table_path(entry, name)
        if path is None:
            return pd.DataFrame(columns=columns)
        key = "run_id" if name == "roles" else "trajectory_id"
        predicate = ds.field(key) == trajectory_id
        graph = entry["manifest"].get("graph") or {}
        if name == "edges" and graph.get("edges_threshold") is not None and equal.get("threshold") is not None:
            predicate &= ds.field("similarity") < equal["threshold"]
            equal["threshold"] = graph["edges_threshold"]
        for column, value in equal.items():
            if isinstance(value, list):
                predicate &= ds.field(column).isin(value)
            elif value is not None:
                predicate &= ds.field(column) == value
        groups = self._plot_files(export_id, name, trajectory_id, equal.get("metric"))
        if groups == []:
            schema = pq.read_schema(path)
            return schema.empty_table().select(columns or schema.names).to_pandas()
        return self._scanner(groups or path, columns, predicate).to_table().to_pandas(use_threads=False)

    def choices(self, export_id, name, trajectory_id, column):
        """Cache only distinct menu values, scanning narrow columns in bounded batches."""
        entry = self.entry(export_id)
        index = self._index(export_id)
        if index is not None and (name, column) in {("checkpoints", "step"), ("checkpoints", "threshold"),
                ("components", "metric"), ("components", "component"), ("behavior", "units")}:
            return index["choices"].get(trajectory_id, {}).get(column, [])
        key = (export_id, entry["manifest_sha256"], name, trajectory_id, column)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        path = self._table_path(entry, name)
        values = set()
        if path is not None and column in pq.read_schema(path).names:
            scanner = self._scanner(path, [column], ds.field("trajectory_id") == trajectory_id)
            for batch in scanner.to_batches():
                values.update(batch.column(0).drop_null().unique().to_pylist())
        result = sorted(values)
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > self.cache_entries:
                self._cache.popitem(last=False)
        return result

    def layout_inventory(self, export_id, trajectory_id):
        """Keep all observed components for stable positions across checkpoints and metrics."""
        columns = ["component", "layer", "head"]
        path = self._table_path(self.entry(export_id), "components")
        positions = {}
        groups = self._plot_files(export_id, "components", trajectory_id, None)
        scanner = self._scanner(groups or path, columns, ds.field("trajectory_id") == trajectory_id)
        for batch in scanner.to_batches():
            for component, layer, head in batch.to_pandas().drop_duplicates("component").itertuples(index=False, name=None):
                positions.setdefault(component, (layer, head))
        return pd.DataFrame([(name, *position) for name, position in positions.items()], columns=columns)

    def steps(self, export_id, trajectory_id):
        return self.choices(export_id, "checkpoints", trajectory_id, "step")

    def thresholds(self, export_id, trajectory_id):
        return self.choices(export_id, "checkpoints", trajectory_id, "threshold")

    def metrics(self, export_id, trajectory_id):
        return self.choices(export_id, "components", trajectory_id, "metric")

    def cache_size(self):
        return len(self._cache)
