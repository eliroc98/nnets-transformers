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

SCHEMA = "normalized-experiment-v1"
TABLES = ("checkpoints", "components", "edges", "behavior", "inventory", "roles")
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
        self.refresh()

    # -- catalog -----------------------------------------------------------
    def refresh(self):
        """Rescan roots; only completed, checksum-valid exports are browsable."""
        catalog, problems = {}, []
        for root in self.roots:
            if not root.exists():
                problems.append({"path": str(root), "problem": "artifact root does not exist"})
                continue
            candidates = [root] if (root / "manifest.json").is_file() else sorted(
                p.parent for p in root.rglob("manifest.json") if not any(part.startswith(".") for part in p.relative_to(root).parts))
            for path in candidates:
                try:
                    entry = self._entry(path, root)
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

    def _entry(self, path, root=None):
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema_version") != SCHEMA:
            return None
        if manifest.get("state") != "completed":
            raise ValueError("export is not completed")
        sha = _sha(manifest_path)
        for name, expected in manifest.get("files", {}).items():
            if Path(name).name != name:
                raise ValueError(f"invalid file name {name!r}")
            file = path / name
            stat = file.stat()
            key = (str(file.resolve()), stat.st_mtime_ns, stat.st_size)
            if self._verified.get(key) != expected:
                if _sha(file) != expected:
                    raise ValueError(f"checksum failed: {name}")
                self._verified[key] = expected
        tables = {name: path / file for name, file in manifest.get("tables", {}).items()}
        missing = [name for name in ("checkpoints", "components") if name not in tables]
        if missing:
            raise ValueError(f"missing required tables: {missing}")
        name = str(path.relative_to(root)) if root is not None and path != root else path.name
        return {"id": f"{name.replace('/', '__')}-{sha[:10]}", "name": name, "path": str(path.resolve()), "manifest_sha256": sha,
                "manifest": manifest, "tables": tables, "legacy": bool(manifest.get("legacy", False)),
                "limitations": manifest.get("limitations", [])}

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
            frame = pd.read_parquet(entry["tables"][name])
        with self._lock:
            self._cache[key] = frame
            while len(self._cache) > self.cache_entries:
                self._cache.popitem(last=False)
        return frame

    def available(self, export_id, name):
        return name in self.entry(export_id)["tables"] and not self.table(export_id, name).empty

    def trajectories(self, export_id):
        checkpoints = self.table(export_id, "checkpoints")
        fields = [f for f in TRAJECTORY_FIELDS if f in checkpoints.columns]
        frame = checkpoints[fields].drop_duplicates("trajectory_id").reset_index(drop=True)
        counts = checkpoints.groupby("trajectory_id").step.nunique()
        frame["checkpoints"] = frame.trajectory_id.map(counts)
        return frame

    def identify(self, export_id):
        """(collection, model, task) for an export. Collection is the top path segment
        (e.g. 'full' in exports/full/<model>/<task>); model/task come from the data,
        falling back to the export path. Cached on the catalog entry."""
        entry = self.entry(export_id)
        if "_identity" in entry:
            return entry["_identity"]
        parts = Path(entry["name"]).parts
        collection = parts[0] if parts else entry["name"]
        checkpoints = self.table(export_id, "checkpoints")
        model = str(checkpoints["model_id"].iloc[0]) if not checkpoints.empty and "model_id" in checkpoints else None
        task = str(checkpoints["task"].iloc[0]) if not checkpoints.empty and "task" in checkpoints else None
        if model is None:
            model = parts[1] if len(parts) >= 3 else entry["name"]
        if task is None:
            task = parts[-1] if len(parts) >= 3 else "all"
        entry["_identity"] = (collection, model, task)
        return entry["_identity"]

    def exports_frame(self):
        """One row per export with its (collection, model, task) selectors, for the top-level dropdowns."""
        rows = [{"export_id": eid, "collection": c, "model": m, "task": t, "legacy": e["legacy"]}
                for eid, e in self.catalog.items() for (c, m, t) in [self.identify(eid)]]
        return pd.DataFrame(rows, columns=["export_id", "collection", "model", "task", "legacy"])

    def select(self, export_id, name, trajectory_id, **equal):
        """Rows of one trajectory, with optional exact-match filters (threshold, metric, step, ...)."""
        frame = self.table(export_id, name)
        if frame.empty:
            return frame
        key = "run_id" if name == "roles" else "trajectory_id"
        mask = frame[key] == trajectory_id
        graph = self.entry(export_id)["manifest"].get("graph") or {}
        if name == "edges" and graph.get("edges_threshold") is not None and equal.get("threshold") is not None:
            # Slim exports store edges once at the highest threshold; lower thresholds are subsets.
            threshold = equal.pop("threshold")
            mask &= (frame.threshold == graph["edges_threshold"]) & (frame.similarity < threshold)
        for column, value in equal.items():
            if value is None:
                continue
            mask &= frame[column] == value
        return frame[mask]

    def steps(self, export_id, trajectory_id):
        rows = self.select(export_id, "checkpoints", trajectory_id)
        return sorted(int(s) for s in rows.step.unique())

    def thresholds(self, export_id, trajectory_id):
        rows = self.select(export_id, "checkpoints", trajectory_id)
        return sorted(float(t) for t in rows.threshold.unique())

    def metrics(self, export_id, trajectory_id):
        rows = self.select(export_id, "components", trajectory_id)
        return sorted(rows.metric.unique()) if not rows.empty else []

    def cache_size(self):
        return len(self._cache)
