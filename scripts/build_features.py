"""Backfill the RQ feature tables onto existing normalized exports.

Writes `trajectory_features`, `trajectory_metric_features` and `hub_composition` alongside the
normalized parquet tables and registers them (with checksums) in each manifest, so the
dashboard's Repository discovers and verifies them. Does NOT rebuild influence graphs.

Memory-bounded by construction: the large `components` table is never loaded whole. It is
scanned one (trajectory, threshold) slice at a time with Arrow column projection + predicate
pushdown, so peak memory is a single setting's worth of rows regardless of grid size. Still,
this is heavy work — run it on a COMPUTE NODE, not login2ng:

    srun --immediate=10 --account=TasCN --partition=math --gres=gpu:1 --pty \
        bash -lc 'source scripts/cluster_env.sh && python scripts/build_features.py exports/full'
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from nnets_transformer.analysis.features import (
    trajectory_features, metric_features, composition_features, hmm_regime_features, HUB_QUANTILES)
from nnets_transformer.analysis.longitudinal import role_dynamics, ELBOW_QUANTILE
from nnets_transformer.observability import atomic_json

COMPONENT_COLUMNS = ["trajectory_id", "threshold", "resolution", "graph_version",
                     "metric", "step", "component", "value"]


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _slice(dataset, trajectory_id, threshold):
    predicate = (ds.field("trajectory_id") == trajectory_id) & (ds.field("threshold") == threshold)
    return dataset.to_table(columns=COMPONENT_COLUMNS, filter=predicate).to_pandas()


def _pair_features(task):
    """Per-(trajectory, threshold) feature parts (module-level so it is picklable for a process pool).

    Re-opens the components dataset inside the worker and reads only its own slice, preserving the
    memory-bounded one-slice-at-a-time property regardless of worker count."""
    directory, trajectory_id, threshold, quantiles = task
    components = ds.dataset(Path(directory) / "components.parquet", format="parquet")
    inventory = _distinct(Path(directory) / "inventory.parquet", ["component", "site"])
    chunk = _slice(components, trajectory_id, threshold)
    if chunk.empty:
        return None
    return (metric_features(chunk, quantiles),
            composition_features(chunk, inventory, quantiles),
            role_dynamics(chunk.assign(run_id=chunk.trajectory_id), ELBOW_QUANTILE))


def _distinct(path, columns):
    """Distinct rows over a few projected columns, scanned in bounded batches."""
    dataset = ds.dataset(path, format="parquet")
    seen = set()
    for batch in dataset.scanner(columns=columns, batch_size=8192, use_threads=False).to_batches():
        seen.update(map(tuple, batch.to_pandas().itertuples(index=False, name=None)))
    return pd.DataFrame(sorted(seen), columns=columns)


def _augment_roles_with_elbow(directory, manifest, role_parts):
    """Append the elbow top-k role dynamics (members) to the existing roles table, idempotently.

    The roles table is produced by `normalize` (not here) and carries per-step hub members per
    quantile; we add the ELBOW_QUANTILE rows so the dashboard's overlap/member views can use the
    elbow definition too. Re-running first drops any prior elbow rows, so this is safe to repeat."""
    path = directory / "roles.parquet"
    if not path.exists() or not role_parts:
        return None
    existing = pd.read_parquet(path)
    existing = existing[existing["quantile"] != ELBOW_QUANTILE]
    elbow = pd.concat(role_parts, ignore_index=True).reindex(columns=existing.columns)
    combined = pd.concat([existing, elbow], ignore_index=True)
    temporary = path.with_suffix(".parquet.tmp")
    combined.to_parquet(temporary, index=False)
    temporary.replace(path)
    manifest.setdefault("tables", {})["roles"] = path.name
    manifest.setdefault("files", {})[path.name] = _sha(path)
    return "roles(+elbow)"


def backfill(directory, quantiles=HUB_QUANTILES, overwrite=False, jobs=1):
    """Write the three feature tables into `directory` and register them in its manifest.

    `jobs > 1` fans the independent per-(trajectory, threshold) feature work and the HMM fits across
    a process pool. `pool.map` preserves order, so the output is identical to the sequential path.
    Each worker reads only its own slice, so the memory-bounded property is preserved. Must be called
    from a non-daemon process (i.e. NOT from inside another process pool) — nest via per-model jobs
    across nodes, not nested pools within a node."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())

    checkpoints = pd.read_parquet(directory / "checkpoints.parquet")  # small (graph summaries only)
    behavior = _distinct(directory / "behavior.parquet", ["trajectory_id", "metric"])

    pairs = list(checkpoints[["trajectory_id", "threshold"]].drop_duplicates().itertuples(index=False, name=None))
    tasks = [(str(directory), trajectory_id, threshold, quantiles) for trajectory_id, threshold in pairs]
    if jobs and jobs > 1 and len(tasks) > 1:
        # "spawn" (not fork): we have already touched BLAS/pyarrow thread pools above, and forking that
        # state deadlocks. Spawn starts clean workers; _pair_features is module-level so it imports.
        import multiprocessing
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_pair_features, tasks, chunksize=max(1, len(tasks) // (jobs * 4) or 1)))
    else:
        results = [_pair_features(task) for task in tasks]
    metric_parts, composition_parts, role_parts = [], [], []
    for result in results:
        if result is None:
            continue
        metric, composition, role = result
        metric_parts.append(metric)
        composition_parts.append(composition)
        role_parts.append(role)

    tf_table = trajectory_features(checkpoints, behavior)
    mf_table = pd.concat(metric_parts, ignore_index=True) if metric_parts else pd.DataFrame()
    outputs = {
        "trajectory_features": tf_table,
        "trajectory_metric_features": mf_table,
        "hub_composition": pd.concat(composition_parts, ignore_index=True) if composition_parts else pd.DataFrame(),
        # Heavy (one HMM fit per signal/n_states), so precomputed here rather than on dashboard render.
        "hmm_regimes": hmm_regime_features(tf_table, mf_table, jobs=jobs) if not mf_table.empty else pd.DataFrame(),
    }
    written = []
    for name, frame in outputs.items():
        path = directory / f"{name}.parquet"
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace")
        temporary = path.with_suffix(".parquet.tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
        manifest.setdefault("tables", {})[name] = path.name
        manifest.setdefault("files", {})[path.name] = _sha(path)
        written.append(name)
    roles_written = _augment_roles_with_elbow(directory, manifest, role_parts)
    if roles_written:
        written.append(roles_written)
    atomic_json(manifest_path, manifest)
    return written


def _leaves(roots):
    leaves = []
    for root in map(Path, roots):
        if (root / "manifest.json").is_file():
            leaves.append(root)
            continue
        leaves += sorted(p.parent for p in root.rglob("manifest.json")
                         if not any(part.startswith(".") for part in p.relative_to(root).parts))
    return leaves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", default=["exports/full"],
                        help="export directories or roots to walk (default: exports/full)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing feature tables")
    parser.add_argument("--jobs", type=int, default=1,
                        help="process exports (leaves) in parallel across a process pool")
    parser.add_argument("--inner-jobs", type=int, default=1,
                        help="parallelism WITHIN a leaf (per-threshold feature + HMM fits). Use this "
                             "instead of --jobs when a single model/leaf dominates: one model per node "
                             "with --jobs 1 --inner-jobs <cores>. Cannot combine with --jobs > 1 "
                             "(no nested process pools), so --jobs > 1 forces inner-jobs back to 1.")
    arguments = parser.parse_args()
    leaves = _leaves(arguments.roots or ["exports/full"])
    if arguments.jobs <= 1:
        for leaf in leaves:
            print(f"wrote {backfill(leaf, overwrite=arguments.overwrite, jobs=arguments.inner_jobs)} -> {leaf}",
                  flush=True)
        return
    # Leaf-level pool workers are daemonic and cannot spawn children, so within-leaf parallelism is off here.
    with ProcessPoolExecutor(max_workers=arguments.jobs) as pool:
        futures = {pool.submit(backfill, leaf, HUB_QUANTILES, arguments.overwrite, 1): leaf for leaf in leaves}
        for future in as_completed(futures):
            leaf = futures[future]
            print(f"wrote {future.result()} -> {leaf}", flush=True)


if __name__ == "__main__":
    main()
