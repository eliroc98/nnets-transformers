"""Read-only, CPU-only queries over normalized experiment exports.

An export is a directory written by `analysis.export.normalize` (or the explicit
legacy importer) with a completed `normalized-experiment-v1` manifest. Files are
checksum-verified before use; results are cached per manifest hash, so a new
artifact version is never served from a stale cache entry.

The exporter splits a training run wherever the tokenizer files of a checkpoint branch differ,
even when the evaluation data is identical (e.g. pythia-2.8b: steps 0-25000 and 27000-142000).
Such pieces are joined here into one trajectory, so plots cover every recorded checkpoint.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from nnets_transformer.analysis.longitudinal import hub_set, set_dynamics
from .index import group_id, plot_directory, read_index

SCHEMA = "normalized-experiment-v1"
TABLES = ("checkpoints", "components", "edges", "behavior", "inventory", "roles",
          "trajectory_features", "trajectory_metric_features", "hub_composition", "hmm_regimes")
# Trajectory identity: the condition keys that define one training-progression series.
TRAJECTORY_FIELDS = ("trajectory_id", "model_id", "training_seed", "task", "replacement", "replacement_condition",
                     "scoring_version", "evaluation_sha256", "dtype", "graph_version", "resolution")
# Checkpoints left out of every view and fit, by model name without its organization. The exports still
# hold them; table() returns them. These Pythia-12B weights were re-uploaded in January 2024 and are
# degraded: 2-4x the perplexity of neighbouring checkpoints on identical text (see README). New sweeps
# skip them too (KNOWN_CORRUPT in scripts/run_everything.sh). Saved fits are keyed by this file.
EXCLUDED_STEPS = {"pythia-12b": (35000, 36000, 44000, 49000, 51000, 59000)}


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

    def excluded_steps(self, export_id):
        """Checkpoints of this export that are recorded but left out (EXCLUDED_STEPS)."""
        return EXCLUDED_STEPS.get(self.identify(export_id)[1].split("/")[-1], ())

    # -- tables --------------------------------------------------------------
    def table(self, export_id, name):
        """A whole table as exported, including excluded checkpoints: for packaging and indexing."""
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

    def recorded_trajectories(self, export_id):
        """Trajectories as exported, before joining tokenizer-only splits or leaving out checkpoints."""
        index = self._index(export_id)
        if index is not None:
            return pd.DataFrame(index["trajectories"])
        checkpoints = self.table(export_id, "checkpoints")
        fields = [f for f in TRAJECTORY_FIELDS if f in checkpoints.columns]
        frame = checkpoints[fields].drop_duplicates("trajectory_id").reset_index(drop=True)
        counts = checkpoints.groupby("trajectory_id").step.nunique()
        frame["checkpoints"] = frame.trajectory_id.map(counts)
        return frame

    def _joined(self, export_id):
        """{joined trajectory id: recorded ids}. The id is that of the piece with most checkpoints.

        Pieces are joined only if every recorded condition agrees, the evaluation data hash is known
        and equal, and no checkpoint occurs twice."""
        entry = self.entry(export_id)
        if "_joined" not in entry and "evaluation_sha256" not in pq.read_schema(entry["tables"]["checkpoints"]).names:
            entry["_joined"] = {}  # Nothing can be joined; do not load the table to find out.
        if "_joined" not in entry:
            frame = self.recorded_trajectories(export_id)
            groups = {}
            for row in frame.to_dict("records"):
                tid, evaluation = row["trajectory_id"], row.get("evaluation_sha256")
                known = isinstance(evaluation, str) and evaluation
                key = tuple(str(row.get(f)) for f in TRAJECTORY_FIELDS if f != "trajectory_id") if known else tid
                groups.setdefault(key, []).append(tid)
            joined = {}
            for ids in groups.values():
                if len(ids) > 1:
                    steps = {tid: self._choices(export_id, "checkpoints", tid, "step") for tid in ids}
                    if len(set().union(*steps.values())) == sum(map(len, steps.values())):
                        joined[max(ids, key=lambda tid: len(steps[tid]))] = ids
                        continue
                joined.update({tid: [tid] for tid in ids})
            entry["_joined"] = joined
        return entry["_joined"]

    def resolve(self, export_id, trajectory_id):
        """Joined id of a recorded trajectory id (saved views may name any piece); else unchanged."""
        for joined, ids in self._joined(export_id).items():
            if trajectory_id in ids:
                return joined
        return trajectory_id

    def pieces(self, export_id, trajectory_id):
        """Recorded trajectory ids that make up a trajectory."""
        return self._joined(export_id).get(self.resolve(export_id, trajectory_id), [trajectory_id])

    def trajectories(self, export_id):
        frame, joined = self.recorded_trajectories(export_id), self._joined(export_id)
        excluded = self.excluded_steps(export_id)
        if not excluded and (not joined or len(joined) == len(frame)):
            return frame
        counts = frame.set_index("trajectory_id").checkpoints
        if joined:
            frame = frame[frame.trajectory_id.isin(joined)]
        frame = frame.reset_index(drop=True)
        frame["checkpoints"] = [len(self.steps(export_id, tid)) if excluded else int(counts[joined[tid]].sum())
                                for tid in frame.trajectory_id]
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
            metrics = [metric] if metric is not None else self._choices(export_id, "components", trajectory_id, "metric")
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
        """Rows of one trajectory, over all of its recorded pieces, without excluded checkpoints."""
        ids = self.pieces(export_id, trajectory_id)
        if len(ids) == 1 and not self.excluded_steps(export_id):
            return self._select(export_id, name, ids[0], columns, **equal)
        if name == "hmm_regimes":
            # Fitted per piece and on every recorded checkpoint, so states do not carry over: callers refit.
            return self._select(export_id, name, ids[0], columns, **equal).iloc[:0]
        relinked = name in {"roles", "trajectory_metric_features"}
        wanted = {k: equal.pop(k) for k in ("step",) if relinked and equal.get(k) is not None}
        parts = [self._select(export_id, name, tid, None if relinked else columns, **equal) for tid in ids]
        rows = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
        if "step" in rows:
            rows = rows.sort_values("step", kind="stable", ignore_index=True)
        joined = self.resolve(export_id, trajectory_id)
        for key in {"trajectory_id"} | ({"run_id"} if name == "roles" else set()):
            if key in rows:
                rows[key] = joined
        if relinked and len(rows):
            rows = self._relink(export_id, joined, name, rows)
            for column, value in wanted.items():
                rows = rows[rows[column].isin(value if isinstance(value, list) else [value])]
            rows = rows.reset_index(drop=True)
        return rows[columns] if columns and relinked else rows

    def _relink(self, export_id, trajectory_id, name, rows):
        """Recompute churn and final overlap, which the export measured within each piece only and
        against the previous recorded checkpoint, even one that is now excluded."""
        keys = ["threshold", "metric", "quantile"]
        churn, final = {}, {}
        for (threshold, metric, quantile), group in rows.groupby(keys):
            links = self._links(export_id, trajectory_id, threshold, metric, quantile,
                                group if name == "roles" else None)
            for index, step in group.step.items():
                churn[index], final[index] = links.get(int(step), (None, None))
        return rows.assign(churn=pd.Series(churn, dtype=float), final_jaccard=pd.Series(final, dtype=float))

    def _links(self, export_id, trajectory_id, threshold, metric, quantile, roles=None):
        """{step: (churn, final overlap)} over a joined run; small, so kept as long as its catalog entry."""
        cached = self.entry(export_id).setdefault("_links", {}).setdefault((trajectory_id, threshold, quantile), {})
        if metric not in cached:
            if roles is None:
                roles = self._pieces_rows(export_id, "roles", trajectory_id, ["metric", "step", "members"],
                                          threshold=threshold, quantile=quantile)
            if len(roles):
                sets = {m: {int(step): set(members) for step, members in zip(g.step, g.members)}
                        for m, g in roles.groupby("metric")}
            else:  # Members are saved for some quantiles only.
                rows = self._pieces_rows(export_id, "components", trajectory_id, ["metric", "step", "component", "value"],
                                         threshold=threshold)
                sets = {m: self._hub_sets(g, quantile) for m, g in rows.groupby("metric")}
            cached.update({m: set_dynamics(by_step) for m, by_step in sets.items()})
        return cached.get(metric, {})

    def churn_by_threshold(self, export_id, trajectory_id, quantile):
        """Hub churn (threshold, metric, step, churn) at every threshold, from few reads.

        The recorded churn is kept wherever the previous checkpoint belongs to the same piece; only the
        checkpoints that follow one from another piece, or an excluded one, are recomputed. select() recomputes all of a joined
        run instead. The two agree except where components tie exactly at the elbow cut: which of them
        count as hubs is then arbitrary (it follows row order), so either value is equally valid."""
        pieces = [self._select(export_id, "trajectory_metric_features", tid,
                               ["threshold", "metric", "step", "churn"], quantile=quantile).assign(piece=i)
                  for i, tid in enumerate(self.pieces(export_id, trajectory_id))]
        rows = pd.concat(pieces, ignore_index=True).sort_values(["threshold", "metric", "step"], ignore_index=True)
        rows["churn"] = rows.churn.astype(float)
        previous = rows.groupby(["threshold", "metric"])[["step", "piece"]].shift()
        gap = pd.Series(False, index=rows.index)
        for step in self.excluded_steps(export_id):
            gap |= (previous.step < step) & (step < rows.step)
            rows.loc[previous.step.isna() & (step < rows.step), "churn"] = np.nan  # nothing left to compare with
        crossing = rows[previous.piece.notna() & ((previous.piece != rows.piece) | gap)]
        if len(crossing):
            before = previous.step[crossing.index].astype(int)
            steps = sorted({int(s) for s in (*crossing.step, *before)})
            values = self._pieces_rows(export_id, "components", trajectory_id,
                                       ["threshold", "metric", "step", "component", "value"], step=steps)
            sets = {key: self._hub_sets(group, quantile) for key, group in values.groupby(["threshold", "metric"])}
            for row in crossing.itertuples():
                own = sets.get((row.threshold, row.metric), {})
                pair = {step: own[step] for step in (before[row.Index], int(row.step)) if step in own}
                rows.loc[row.Index, "churn"] = set_dynamics(pair)[int(row.step)][0] if len(pair) == 2 else None
        return rows.drop(columns="piece")

    def composition_by_threshold(self, export_id, trajectory_id, quantile):
        """Hub composition (threshold, metric, step, type, fraction) at every threshold, across pieces.

        Each step's composition is self-contained — the hub-member type fractions at that checkpoint —
        so, unlike churn, no cross-piece boundary needs recomputing: the pieces' rows are concatenated."""
        return self._pieces_rows(export_id, "hub_composition", trajectory_id,
                                 ["threshold", "metric", "step", "type", "fraction"], quantile=quantile)

    def _pieces_rows(self, export_id, name, trajectory_id, columns, **equal):
        """Rows of all pieces of a trajectory, piece after piece.

        The components table of a joined run is large and not sorted by trajectory, so reading a piece
        scans all of it: read the pieces together, in one multi-threaded scan."""
        ids = self.pieces(export_id, trajectory_id)
        entry = self.entry(export_id)
        if name != "components" or len(ids) == 1 or plot_directory(entry).is_dir():
            return pd.concat([self._select(export_id, name, tid, columns, **equal) for tid in ids], ignore_index=True)
        predicate = ds.field("trajectory_id").isin(ids)
        if self.excluded_steps(export_id):
            predicate &= ~ds.field("step").isin(list(self.excluded_steps(export_id)))
        for column, value in equal.items():
            if value is not None:
                predicate &= ds.field(column).isin(value) if isinstance(value, list) else ds.field(column) == value
        rows = ds.dataset(self._table_path(entry, name), format="parquet").scanner(
            columns=list(dict.fromkeys(["trajectory_id", *columns])), filter=predicate, batch_size=65536,
            batch_readahead=4, fragment_readahead=1, use_threads=True).to_table().to_pandas()
        return pd.concat([rows[rows.trajectory_id == tid][columns] for tid in ids], ignore_index=True)

    @staticmethod
    def _hub_sets(rows, quantile):
        """hub_set of every step of one metric; upper tails are cut for all steps at once."""
        wide = rows.pivot(index="step", columns="component", values="value")
        if not 0 <= quantile <= 1:
            return {int(step): hub_set(values, quantile) for step, values in wide.iterrows()}
        above = wide.gt(wide.quantile(quantile, axis=1, interpolation="linear"), axis=0).to_numpy()
        return {int(step): set(wide.columns[row]) for step, row in zip(wide.index, above)}

    def _select(self, export_id, name, trajectory_id, columns=None, **equal):
        """Apply trajectory and plot filters in Arrow before materializing pandas rows."""
        entry = self.entry(export_id)
        path = self._table_path(entry, name)
        if path is None:
            return pd.DataFrame(columns=columns)
        key = "run_id" if name == "roles" else "trajectory_id"
        predicate = ds.field(key) == trajectory_id
        excluded = self.excluded_steps(export_id)
        if excluded and "step" in pq.read_schema(path).names:
            predicate &= ~ds.field("step").isin(list(excluded))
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
        ids = self.pieces(export_id, trajectory_id)
        if len(ids) == 1:
            return self._choices(export_id, name, ids[0], column)
        return sorted(set().union(*(self._choices(export_id, name, tid, column) for tid in ids)))

    def _choices(self, export_id, name, trajectory_id, column):
        """Distinct menu values, without excluded checkpoints."""
        values = self._recorded_choices(export_id, name, trajectory_id, column)
        excluded = self.excluded_steps(export_id) if column == "step" else ()
        return [v for v in values if v not in excluded] if excluded else values

    def _recorded_choices(self, export_id, name, trajectory_id, column):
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
        for tid in self.pieces(export_id, trajectory_id):
            groups = self._plot_files(export_id, "components", tid, None)
            scanner = self._scanner(groups or path, columns, ds.field("trajectory_id") == tid)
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
