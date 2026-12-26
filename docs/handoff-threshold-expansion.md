# Handoff: expand export thresholds to the full 0.0–1.0 / 0.05 grid

**Author:** session 2026-12-26 (after the pythia-2.8b serubu03 re-run was merged + exported).
**Status:** open, ready to run. Self-contained for a fresh session.

## Goal
Re-export every model with circuit thresholds **0.0, 0.05, 0.10, … , 1.00** (21 values) instead of the
current default `0.1,0.3,0.5,0.7`. The four existing values are a subset of the new grid, so a single
re-export with the full grid supersedes them (no "skip" logic needed — see why below).

Full grid as a CLI string:
```
0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0
```

## Why this is CHEAP (no GPU re-sweep)
Thresholds are a **pure export-time, CPU post-processing** parameter — **not** a sweep parameter.
`scripts/export_results.py` passes `--thresholds` into `nnets_transformer.analysis.export.normalize()`
([src/nnets_transformer/analysis/export.py:45](../src/nnets_transformer/analysis/export.py#L45)), which
reads each cell's raw `behavior_measurements.parquet` (computed once by the GPU sweep) and loops the
thresholds to build graphs. Edges are stored once at the highest threshold because
"lower-threshold edge sets are exact subsets" ([export.py:52-53](../src/nnets_transformer/analysis/export.py#L52)).

**Consequence:** expanding thresholds = re-running the CPU export. No GPU, no re-running the sweep.
The export is built in a hidden folder and swapped in atomically, so it is safe to run while sweeps
are live and it overwrites the old 4-threshold tables cleanly.

## Run it on the `evaluation` / `light` partition (fast path — NOT `math`)
Node access for this user (`sacctmgr show assoc user=$USER`):
- `tascn` → `math` (4 nodes, QOS **requires `--gres=gpu:1`** even for CPU work — avoid for this)
- **`evaluation` → `light` (25 nodes, ~20 idle, 755 GB RAM/node, CPU, no GPU gres needed)** ← use this
- `giuffre` → `a100-gpu`, `light`

The export + feature rebuild is CPU-only, so `evaluation`/`light` is far better than `math`: ~20 idle
nodes vs ~2, no GPU contention with the running sweeps. Confirmed a plain CPU job runs there with no GRES.

### Step 1 — re-export all models (parallel, one job per model)
Each model's export is independent, so fan out across `light` nodes. Example for a single model:
```bash
cd /exa/projects/TasCN/nnets-transformer
GRID=0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0
srun --account=evaluation --partition=light --immediate=60 --cpus-per-task=8 --mem=64G --time=04:00:00 \
  bash -lc "source scripts/cluster_env.sh && \
    poetry run python -u scripts/export_results.py --runs runs/full --exports exports/full \
      --model pythia-2.8b --thresholds $GRID"
```
Launch one such `srun` per model (`pythia-14m 31m 70m 160m 410m 1b 1.4b 2.8b 6.9b 12b`), backgrounded, so
they run concurrently on separate nodes. Each is ~10–40 min (scales with model/cell count). **Do NOT
re-export `pythia-12b` until its sweep job finishes** (see "Live jobs" below) — export reads only
completed cells, but wait so the grid is over the final cell set.

### Step 2 — rebuild feature tables (per model or all) + dashboard index
Features derive from the exported tables (including the timeseries `regime_path` features), so rebuild
after the re-export:
```bash
srun --account=evaluation --partition=light --immediate=60 --cpus-per-task=8 --mem=64G --time=02:00:00 \
  bash -lc "source scripts/cluster_env.sh && \
    poetry run python scripts/build_features.py exports/full --overwrite --jobs 8 && \
    poetry run python -m nnets_transformer.dashboard build-index"
```
`build_features.py <root> --overwrite --jobs N` walks leaves under the root; pass `exports/full` for all
models, or `exports/full/pythia-2.8b` to scope to one.

### Step 3 — verify the new grid is present
```bash
srun --account=evaluation --partition=light --immediate=60 --mem=8G --time=00:10:00 \
  bash -lc "source scripts/cluster_env.sh && poetry run python - <<'PY'
import pyarrow.parquet as pq
t = pq.read_table('exports/full/pythia-2.8b/induction/checkpoints.parquet', columns=['threshold']).to_pandas()
print(sorted(t.threshold.unique()))
PY"
```
Expect all 21 values. Note: threshold `0.0` likely yields empty graphs and `1.0` the densest (edge rule is
`similarity < threshold`); both are included because the request was the full range — flag if either breaks
a downstream figure.

## Cost / timing — the FEATURE REBUILD is the bottleneck, not the export
Observed 2026-12-26: rebuilding features for **one** model (pythia-2.8b) at the **current 4 thresholds**
did **not finish within 1 hour** on a `light` node (`--cpus-per-task=8 --jobs 8`). Reason: `build_features`
fits `hmm_regimes` (one HMM per signal/n_states) + KMeans in `composition`/`role` features
([scripts/build_features.py:76](../scripts/build_features.py#L76)). These were near-instant when 2.8b was a
flat/constant trajectory, but the corrected data varies across 141 steps, so the fits are now real and slow.

**Implication for the 21-threshold grid:** `build_features` cost scales with the number of thresholds, so
expect the feature rebuild to be **~5× heavier** than the 4-threshold case — potentially several hours per
model. The *export* itself is cheap by comparison. So:
- Give feature-rebuild jobs a large `--time` (e.g. `08:00:00`+) and run them per-model, fanned out across
  `light` nodes (one model per node, 10 nodes, all independent).
- `--jobs` only parallelizes across the 5 task leaves within a model, so the wall time per model ≈ the
  slowest single task. Fanning out per-model across nodes is what buys the real speedup.
- Consider rebuilding features per-task on separate nodes if a single model is still too slow
  (`build_features.py exports/full/<model>/<task>`), though each task leaf is itself single-process.

## Gotchas (from prior dashboard-debugging memory)
- **`/home/scratch` is login-local — compute nodes cannot see it.** Keep any driver scripts under `/exa`.
- **`.venv` has no pytest** → use `python -m unittest` for tests.
- **Never run heavy parquet reads unshielded on login2ng** (2 GiB cgroup cap shared with VS Code → OOM-kills
  VS Code). Always use a compute node (this handoff does). login1ng currently has no such cap, but don't rely on it.

## Live jobs at handoff time (do not disturb)
- `influence-pythia-12b` (JOBID 1421345, math02) — the 12b sweep. Still running. **Do not pull the
  `hub-weights-v2` fix commit into the cluster checkout until this finishes** (it hashes `models/` sources).
- The broken pythia-2.8b cluster resume job (1434162) was **cancelled** on 2026-12-26 (it ran old code and
  was re-contaminating the live folder). Its output is parked in
  `runs/full/pythia-2.8b.resume-dec24-broken/` (50 steps) and `.resume-broken-round2/` (1) — delete once
  the 2.8b export is confirmed good.
