"""Build small, manifest-bound selector indexes for already completed exports."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile


def index_path(entry):
    return Path(entry["path"]) / f'.dashboard-v1-{entry["manifest_sha256"]}.json'


def read_index(entry):
    path = index_path(entry)
    if not path.is_file():
        return None
    envelope = json.loads(path.read_bytes())
    payload = envelope["payload"]
    if (hashlib.sha256(payload.encode()).hexdigest() != envelope["sha256"]
            or envelope["manifest_sha256"] != entry["manifest_sha256"]):
        raise ValueError(f"Invalid dashboard index: {path}")
    return json.loads(payload)


def build_index(repo, export_id):
    import pyarrow.parquet as pq

    entry = repo.entry(export_id)
    path = index_path(entry)
    if read_index(entry) is not None:
        return path
    options = defaultdict(dict)
    for name, fields in (("components", ["metric", "component"]), ("behavior", ["units"])):
        source = repo._table_path(entry, name)
        if source is None:
            continue
        with pq.ParquetFile(source) as table:
            columns = [f for f in fields if f in table.schema_arrow.names]
            if not columns or not table.metadata.num_rows:
                continue
            for batch in table.iter_batches(columns=["trajectory_id", *columns], batch_size=16384, use_threads=False):
                # Hash distinct tuples in Arrow before crossing into Python.
                import pyarrow as pa
                unique = pa.Table.from_batches([batch]).group_by(["trajectory_id", *columns], use_threads=False).aggregate([])
                for row in unique.to_pylist():
                    target = options[row["trajectory_id"]]
                    for column in columns:
                        if row[column] is not None:
                            target.setdefault(column, set()).add(row[column])
    checkpoint_rows = repo.table(export_id, "checkpoints")
    trajectories = json.loads(repo.recorded_trajectories(export_id).to_json(orient="records"))
    for tid, group in checkpoint_rows.groupby("trajectory_id"):
        options[tid]["step"] = set(map(int, group.step))
        options[tid]["threshold"] = set(map(float, group.threshold))
    payload = json.dumps({"trajectories": trajectories, "choices": {
        tid: {k: sorted(v) for k, v in fields.items()} for tid, fields in options.items()
    }}, separators=(",", ":"), allow_nan=False)
    envelope = {"manifest_sha256": entry["manifest_sha256"], "payload": payload,
                "sha256": hashlib.sha256(payload.encode()).hexdigest()}
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(envelope, handle)
            handle.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def plot_directory(entry):
    return Path(entry["path"]) / f'.dashboard-plots-v1-{entry["manifest_sha256"]}'


def group_id(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=True).encode()).hexdigest()


def build_plot_groups(repo, export_id):
    """Partition detail tables by trajectory and metric; keep original columns and row order."""
    import os
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    entry = repo.entry(export_id)
    destination = plot_directory(entry)
    if destination.is_dir():
        return destination
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".dashboard-build-") as work:
        result = Path(work) / "plots"
        result.mkdir()
        files = {}
        for name, keys in (("components", ["trajectory_id", "metric"]), ("edges", ["trajectory_id"])):
            source = repo._table_path(entry, name)
            if source is None:
                continue
            with pq.ParquetFile(source) as table:
                if not table.metadata.num_rows:
                    continue
                schema = table.schema_arrow.append(pa.field("_group", pa.string()))
                def batches():
                    for batch in table.iter_batches(batch_size=32768, use_threads=False):
                        # Encode each distinct string once per batch; hash only the group names.
                        fields = [batch.column(k) for k in keys]
                        encoded = pc.binary_join_element_wise(*fields, "\x1f").dictionary_encode()
                        labels = [group_id(value.split("\x1f")) for value in encoded.dictionary.to_pylist()]
                        yield batch.append_column("_group", pc.take(pa.array(labels), encoded.indices))
                ds.write_dataset(batches(), result / name, schema=schema, format="parquet",
                                 partitioning=["_group"], use_threads=False, preserve_order=True,
                                 min_rows_per_group=1024, max_rows_per_group=2048)
            for path in (result / name).glob("*/*.parquet"):
                with path.open("rb") as handle:
                    files[str(path.relative_to(result))] = hashlib.file_digest(handle, "sha256").hexdigest()
        (result / "files.json").write_text(json.dumps(files))
        try:
            os.rename(result, destination)
        except OSError:
            if not destination.is_dir():
                raise
    return destination
