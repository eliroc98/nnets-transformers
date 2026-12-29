# nnets-transformer

How does a Transformer's component influence network evolve during training?

This research project intervenes on internal Transformer activations, measures downstream changes, constructs directed influence graphs, and follows graph topology and component roles across training checkpoints. The fresh runner supports the **Pythia family** (14M–2.8B configured, plus deduplicated and training-seed variants) through a TransformerLens adapter, **exact zero, calibrated-mean and donor activation replacement** (noising and matched denoising), a **seeded induction probe** and the four **Tigges et al. (2024) paper tasks** (IOI, gendered pronouns, greater-than, SVA), with checkpoint-grouped sweeps, CPU analysis/export and a CPU-only dashboard. A second model family, **OLMo 2** (1B then 7B), is supported through a **Hugging Face forward-hook adapter** — distinct from TransformerLens, needing no dependency change — to test whether the structural and role-dynamics phenomena generalise across independently trained families. The OLMo 2 adapter is available on branch `olmo-hf-adapter`, pending merge and clean-logit validation; no OLMo 2 sweeps have been run yet.

The [experiment expansion plan](docs/experiment-expansion-plan.md) describes the proposed modular package, experiment YAMLs, optimization work, additional models, replacement methods, and inference-only NLP tasks. [AGENTS.md](AGENTS.md) provides guidance for contributors and coding agents. The [interactive dashboard plan](docs/dashboard-plan.md) specifies the implemented linked training-metric plots, component drill-down, run comparisons and network exploration from saved results.

The expanded work will run experiments afresh with improved methods while retaining the paper's questions about structural training regimes and component-role stability. Matching historical results is not required; old artifacts are preserved for traceability. See [the active scope and handoff](docs/experiment-expansion-plan.md).

**Current implementation**

| File or directory | Purpose |
|---|---|
| [src/nnets_transformer/](src/nnets_transformer/) | Typed config/CLI, model adapters, tasks, replacements, serial and optimized execution, sweeps, CPU analysis/export, dashboard and attempt logging |
| [configs/](configs/) and [tests/](tests/) | Composed YAMLs and deterministic scientific/execution validation |
| [scripts/](scripts/) | Source-model clean-logit check and execution/logging profilers |
| [pyproject.toml](pyproject.toml) | Poetry dependencies and Python requirement |
| [docs/experiment-expansion-plan.md](docs/experiment-expansion-plan.md) | Design, TODO checklist with completion evidence, and session handoff |

The installable package provides independent adapter/task/replacement/metric/execution modules, composed typed YAMLs, a serial reference and an optimized batched backend validated against it, resumable chunked shards, checkpoint-grouped sweeps, verified CPU analysis/Parquet export, a dashboard and YAML-configured attempt logging. Still open: running the pilot sweeps (T05b/T05c), OLMo 2 (T06, unblocked via a Hugging Face forward-hook adapter — the pinned `transformers==4.56.1` already ships `Olmo2ForCausalLM`, so no dependency change and the Pythia TransformerLens adapter stays frozen; the adapter lives on branch `olmo-hf-adapter`, pending merge after the running Pythia 12B sweep plus clean-logit validation, and no OLMo 2 runs exist) and the optional Appendix D/E diagnostics (T07/T08). Intervention scopes stay with the existing choices: a whole component output or one attention head, applied across all sequence positions.

**Setup**

On the Slurm cluster, load the Python 3.11.0 module and select the project-storage environment in every new shell:

```bash
source scripts/cluster_env.sh
```

The script sets `PROJECT_DIR` to the repository's physical location (currently `/exa/projects/TasCN/nnets-transformer`), `VIRTUAL_ENV=$PROJECT_DIR/.venv`, `POETRY_VIRTUALENVS_CREATE=false`, and `HF_HOME=$PROJECT_DIR/.cache/huggingface`. Poetry and pip caches also stay under project storage. Model YAMLs use `models/hf-cache`, relative to this project-storage checkout. Keep outputs here as well. The user approved replacing the serubu03-only pyenv rules on 19 October 2026.

First setup only, after sourcing the script:

```bash
python -m venv "$VIRTUAL_ENV"
python -m pip install poetry==2.2.1 virtualenv==20.34.0 anyio==4.10.0
poetry config virtualenvs.create
poetry run -- python -c 'import os, sys; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(os.environ["VIRTUAL_ENV"]).resolve(); print(sys.version); print(sys.prefix)'
poetry install --with dashboard,dashboard-test
```

The creation setting must report `false`. Reuse this environment for tests, experiments and the CPU dashboard. The two bootstrap-only pins keep Poetry compatible with the project’s locked dependencies; `python -m pip check` must pass after installation. Install from the existing lockfile; avoid incidental dependency upgrades or lockfile regeneration. TransformerLens remains pinned to Git commit `50ee38b9a20695e90b8ce6a4aa20fd509c8175d9`. Dashboard dependencies are optional (`--with dashboard` for serving, `--with dashboard,dashboard-test` for browser validation). `.python-version` records 3.11.0 for tooling; module loading and the explicit environment select the interpreter.

Check PyTorch without downloading a model:

```bash
poetry run -- python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA available:", torch.cuda.is_available())'
```

The main script selects CUDA when available and otherwise uses the CPU. GPU execution needs a compatible PyTorch/CUDA installation. The expansion plan targets one H100 NVL with approximately 94 GiB of memory.

**Running experiments**

Every command below runs from the repository root after `source scripts/cluster_env.sh`. Run GPU commands inside a Slurm allocation, for example `srun --account=tascn --partition=math --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty bash -l`, then source the environment again. Slurm selects the GPU through `CUDA_VISIBLE_DEVICES`; preserve its setting. Full sweeps use the batch submission below. Each command prints its log directory (`logs/JOB_ID/ATTEMPT_ID/`, with `console.log`, `events.jsonl`, live `status.json` and `invocation.json`) and refuses to overwrite an existing output directory unless `execution.resume=true`.

1. Check the installation without model downloads:

   ```bash
   poetry run -- python -m nnets_transformer.observability --job-id validation -- \
     python -u -m unittest discover -s tests -v
   poetry run -- nnets-transformer --job-id inspect +experiment=pilot command=inspect   # print the resolved pilot YAML only
   ```

2. Bounded end-to-end check on the GPU (about a minute; downloads two Pythia-14M checkpoints):

   ```bash
   poetry run -- nnets-transformer --job-id sweep-smoke \
     +experiment=sweep_smoke resources=h100 resources.disable_optional_vision=true \
     sweep.output_root=runs/sweep-smoke-new
   ```

3. Pilot sweeps (T05): induction plus IOI/pronouns/greater-than/SVA at paper sizes (70/70/200/200; induction 128), zero/mean/matched-donor replacements, every whole component, 12 checkpoints from `step0` to `step143000`. Each checkpoint is downloaded and loaded once for all of its task × replacement cells:

   ```bash
   poetry run -- nnets-transformer --job-id pilot-14m +experiment=pilot model=pythia_14m
   poetry run -- nnets-transformer --job-id pilot-160m +experiment=pilot model=pythia_160m \
     sweep.evict_checkpoint_cache=true
   poetry run -- nnets-transformer --job-id pilot-1b +experiment=pilot model=pythia_1b \
     sweep.evict_checkpoint_cache=true
   ```

   Outputs go to `runs/pilot/<model>/<checkpoint>/<task>/<replacement>/`, with the sweep manifest at `runs/pilot/<model>/sweep.json`. Measured on the H100 NVL, one paper-sized SVA/zero cell takes 14.5 s on Pythia-14M and 72 s on Pythia-1B (plus about 3.5 minutes for each new 1B checkpoint download), using 16 MB and 27 MB of disk. From these measurements, expect roughly 30 minutes for the 14M pilot, about 1 hour for 160M and about 3 hours for 1B (estimates, not measured sweeps). `sweep.evict_checkpoint_cache=true` deletes each downloaded checkpoint after use. Matched donors are undefined for induction, so that cell is skipped and recorded in `sweep.json`.

   Useful overrides:
   - `sweep.examples=64` gives a labeled development subset.
   - `sweep.replacements=[zero,mean,donor,donor_denoising,donor_resample,mean_global]` adds clean→corrupt recovery, seeded resampling and global means.
   - `scope=head` gives head-resolution runs (much larger: 8–16× more interventions).
   - `sweep.checkpoints=[step1000,step8000]` narrows the checkpoints.
   - `model=pythia_160m_seed1` runs a training-seed replicate.
   - `resources.dtype=bfloat16` is an opt-in precision condition; FP32 is the default.

   **Everything (all main Pythia models × all 154 checkpoints × 5 tasks × 6 replacements):** preview with `DRY_RUN=1 scripts/run_everything.sh`, then submit the Slurm array (one task per model):

   ```bash
   mkdir -p logs/slurm
   sbatch --test-only scripts/run_all.sbatch    # validate without submitting
   sbatch scripts/run_all.sbatch               # all ten models, up to four at once
   # Alternative for one model (64G for small models, 128G for large):
   # MODELS="EleutherAI/pythia-1b" scripts/submit_full.sh
   ```

   [The array template](scripts/run_all.sbatch) follows the cluster sbatch template: account `TasCN`, partition `math`, one scheduler-selected GPU per model, 16 CPUs, 128 GiB host RAM, 72 hours, `--get-user-env`, separate output/error logs and `ALL` notifications to `elisabetta.rocchetti@unimi.it`. It runs at most four tasks concurrently, matching the account limit. It delegates execution and requeue handling to [the shared job wrapper](scripts/full_model.sbatch). Choose either the array or `submit_full.sh` for a given full run. The probed `math03` GPU is an H100 PCIe with 81,559 MiB, and compute-node Hugging Face access works. The array reserves 128 GiB for every task to cover 12B. The alternative `submit_full.sh` requests 64 GiB below 2.8B and 128 GiB from 2.8B upward; `SLURM_MAIL_USER` can override its notification address. Intervention batches are 128 below 2.8B, 64 for 2.8B, and 32 for 6.9B/12B to allow for the smaller GPU memory than serubu03. `INTERVENTION_BATCH_SIZE` overrides this. FP32 remains the scientific default.

   The advance `B:TERM@600` signal is forwarded to the active child process group. After shutdown the batch script requests `scontrol requeue`, resuming the same model when scheduled again; `AUTO_REQUEUE=0` disables this. Scientific errors and low-disk stops do not trigger that requeue path. To cancel permanently, use `scancel --signal=KILL JOB_ID`; the next invocation verifies and resumes committed shards. Array output/error append to `logs/slurm/full-grid_ARRAYID_TASKID.{out,err}`; individual submissions use `logs/slurm/influence-MODEL-JOBID.out`, alongside the shared attempt logs. Each model has an exclusive process lock; jobs for different models may run concurrently. This cluster run starts fresh; do not copy the old serubu03 `runs/full/` into it. The underlying `scripts/run_everything.sh` processes its selected models smallest first and writes to `runs/full/`. After each cell it compacts the results (`sweep.compact`). Compaction keeps:
   - the similarity matrix;
   - all per-example behavioral rows;
   - the manifests;
   - per-example cosines as float16.

   It deletes the bulky float32 activation shards (relative L2 and zero-norm fields), so the whole grid needs about 115 GB instead of terabytes. A compacted cell is final: it can be exported and analysed, but not resumed. The script skips models that would not fit above `MIN_FREE_GB` (default 100), and pauses resumably if disk runs low. Ctrl+C stops it; rerunning the same command continues. The grid spans many GPU-days, so jobs must stop and resume across allocations. After each model finishes, the script exports its completed cells to `exports/full/<model>/<task>/`: graph metrics, roles, edges, per-intervention behavior summaries and full provenance. The dashboard reads those exports. Run `scripts/run_everything.sh export` at any time, even while the sweep runs, to refresh the exports with everything completed so far; then click **Refresh artifacts** in the dashboard.

   **Known upstream data issue — `EleutherAI/pythia-12b` `step50000` is corrupt.** The `.bin` shards published for that single revision are missing two tensors, `gpt_neox.layers.30.mlp.dense_h_to_4h.{weight,bias}` (the file is ~210 MB short of every other checkpoint and its index lists 544 tensors while the shards hold 542), so TransformerLens aborts loading it with `Cannot copy out of meta tensor; no data!`. This is upstream corruption, not a cache or loader fault, and there is no safetensors fallback for 12B. A metadata-only size scan of all 154 `pythia-12b` checkpoint branches found **only `step50000`** incomplete. Ten further checkpoints use a different but complete shard split with an identical total size; they are the re-uploads described next.

   **Known upstream data issue — six re-uploaded `EleutherAI/pythia-12b` checkpoints have degraded weights.** Steps 4000, 5000, 6000, 32000, 35000, 36000, 44000, 49000, 51000 and 59000 were re-uploaded to the Hub in January 2024. A GPU check in December 2026 found that `step35000`, `step36000`, `step44000`, `step49000`, `step51000` and `step59000` have 2–4 times the language-model perplexity of neighbouring checkpoints on identical generic text, so the weights themselves are worse; it is not a measurement or tokenizer artifact. Steps 4000, 5000 and 6000 are fine and 32000 is borderline; these four are kept.

   `run_everything.sh` excludes `step50000` and these six by default (`KNOWN_CORRUPT`), leaving 147 checkpoints. To drop others as well, pass `EXCLUDE_CHECKPOINTS` (comma-separated step labels) to `run_everything.sh` or `submit_full.sh`. **The existing 12B exports still contain the six, and re-exporting does not remove them**, because `export_results.py` takes every finished `step*` folder. The dashboard hides them (`EXCLUDED_STEPS` in `dashboard/repository.py`); leave them out of any analysis that reads the exports directly. Example with one more exclusion:

   ```bash
   EXCLUDE_CHECKPOINTS=step32000 MODELS="EleutherAI/pythia-12b" scripts/submit_full.sh
   ```

4. Resume an interrupted sweep by repeating its command with `execution.resume=true`. Completed cells are skipped without loading their checkpoint, and partial cells resume from verified shards. The exact command is also saved as `resume_command` in the attempt's `status.json`. Changed code or scientific settings invalidate resume by design, so use a new `sweep.output_root` for a new condition.

5. Export a trajectory (several checkpoints of one task/replacement) to normalized Parquet tables and a standalone HTML report, on CPU:

   ```bash
   poetry run -- nnets-transformer --job-id export-pilot-14m-ioi-mean +experiment=export \
     "export.inputs=[$(ls -d runs/pilot/pythia-14m/step*/ioi/mean | paste -sd, -)]" \
     output_directory=exports/pilot-14m-ioi-mean
   ```

   `export.inputs` can list several conditions; checkpoints of one condition form one trajectory. The per-example activation table is large and off by default (`export.include_activations=true` adds it for uncompacted runs). Thresholds default to 0.1/0.3/0.5/0.7, and upper-tail roles to the 0.95 quantile. Analysing a single run as a graph remains `+experiment=analysis input_matrix=RUN/similarities.csv output_directory=...`.

6. Browse the exports in the dashboard (CPU-only; reads `exports/` as set in [configs/dashboard.yaml](configs/dashboard.yaml)):

   ```bash
   poetry install --with dashboard          # once
   poetry run -- python -m nnets_transformer.dashboard import-legacy --output exports/legacy-induction   # optional: archived paper results
   poetry run -- python -m nnets_transformer.dashboard serve      # http://127.0.0.1:8050/
   ```

   For full sweeps, the collection, model and task menus use the directory names in `exports/full/<model>/<task>/`. Other layouts read identity fields from one checkpoint row. The dashboard verifies a table’s checksum before its first read, collects selector values in small batches, and filters plot data by the selected trajectory. **Refresh artifacts** also checks all declared file hashes.

   The regression fits over every threshold and replacement take minutes, so they are saved in `cache/dashboard/` and reused on restart. They are refitted when the exports or the fitting code change. The directory is safe to delete.

   From your workstation, use `ssh -L 8050:127.0.0.1:8050 SERVER`. The server binds to localhost unless `allow_remote: true` is set. The tabs are:
   - **Overview:** linked counts/density/behavior; click a point or use previous/next to select a checkpoint.
   - **Components:** rankings, pinned trajectories and a heatmap.
   - **Distributions.**
   - **Role dynamics:** upper-tail membership, turnover and Jaccard.
   - **Compare runs.**
   - **Network:** bounded display with a truncation label and a checkpoint difference view.
   - **Run status / logs:** live sweep progress.

   Trajectory lines are unsmoothed. A median and a shaded SD are drawn only where values vary at a checkpoint: over model sizes in the RQ1/RQ2 trend grids (when RQ1 shows both statistics of a centrality in one plot, only the mean over sizes of each), and across components in the overview's component-metric panels. A line for one experimental setting has neither. A control in the RQ1 and RQ2 tabs puts the mean (solid) and median (dashed) of a quantity in the same trend plot or in separate plots; they are taken over components in RQ1 and over model sizes in RQ2, whose churn has one value per centrality.

   The buttons export the view JSON, the overview chart HTML, the ranking CSV and the checkpoint Parquet, all with provenance. **Load saved view** restores a view, and the share box gives a URL for small selections. **Refresh artifacts** picks up newly completed exports. Browsing never loads models or launches experiments.

Single runs (one checkpoint, task and replacement) use `command=run`, e.g. `+experiment=paper task=sva replacement=mean model=pythia_160m model.checkpoint=step8000 model.revision=resolve model.tokenizer_revision=resolve output_directory=runs/sva-160m-step8000`. `+experiment=paper_smoke` and `+experiment=induction[_smoke]` are bounded development presets. The branch is resolved to an immutable commit before anything is saved.

To take completed full sweeps to a local Mac, create a separate portable snapshot on the cluster (after sourcing `scripts/cluster_env.sh`):

```bash
poetry run -- python scripts/package_results.py --output artifacts/local-results-YYYYMMDD
```

The packager selects only fully completed model sweeps, checks that their five task exports contain every checkpoint/cell, verifies export checksums, and generates nine-page paper-style PDFs plus topology PNG previews for every task/replacement trajectory. It bundles normalized Parquet exports, source/configuration, provenance, a small CPU dependency list and macOS instructions in `artifacts/local-results-YYYYMMDD.tar.gz`, plus a smaller `-plots.tar.gz` archive; both have SHA256 sidecars. If an export is stale, refresh that model using `poetry run -- python scripts/export_results.py --model pythia-MODEL` and rerun packaging with a new output directory. `--reuse-plots PATH` reuses a complete set of reports after verifying their file checksums and exact trajectory/source identities. Packaging never starts or modifies an experiment.

Transfer the archive to your Mac with `scp`, extract it, and open `plots/index.html` immediately for the PDFs/previews; the exported `report.html` files are also standalone. For the linked dashboard, run these commands from the extracted folder:

For the 20 October snapshot, standard ZIP alternatives are available as `artifacts/local-results-20261020-ready.zip` and `artifacts/local-results-20261020-ready-plots.zip`, with `.sha256` sidecars. Both preserve the original tarball contents and pass CRC/member checksum validation. If extraction in Finder fails, try `unzip local-results-20261020-ready.zip` in Terminal, or `tar -xzf local-results-20261020-ready.tar.gz` for the original format. Keep the downloaded file's extension unchanged. Then run the dashboard setup commands inside the extracted folder:

```bash
python3.11 -m venv .local-dashboard
.local-dashboard/bin/python -m pip install -r requirements-dashboard.txt
./start_dashboard.sh
```

Open <http://127.0.0.1:8050/>. Local browsing needs no cluster modules, GPU, model weights or raw run shards. CPU dependencies, including their transitive dependencies for macOS, are pinned to installed versions in the validated cluster environment; macOS installation itself must be checked on the Mac. Source manifests keep original cluster paths as provenance, and local attempts write new logs. The full experiment Poetry lockfile is included for traceability; the smaller requirements file serves local browsing/plotting. The local environment here is only for the extracted dashboard bundle; cluster experiments continue to use the required project environment.

To regenerate plots alone from any normalized export collection on the cluster:

```bash
poetry run -- python scripts/paper_plots.py --input exports/full --output figures/fresh-YYYYMMDD
```

The PDFs cover topology, degree/weight and centrality distributions, role turnover/last-observed-set overlap, checkpoint similarity, component membership lanes, layer occupancy, component traces and overall role profiles. Topology includes all saved thresholds; other views use similarity <0.7 and strict >95th-percentile roles. Plots include initialization and preserve undefined overlaps. Heatmap columns and role-profile averages weight checkpoints equally. Checkpoints whose tokenizer files differ but whose evaluation data and conditions are identical are joined into one trajectory when read (exports keep the recorded split); churn, final-set overlap and HMM regimes are recomputed over the joined run. Each report labels its step range. Fresh figures use corrected graph definitions and do not inherit historical phase boundaries.

**What the runner measures**

Tasks own examples, prediction positions and answer groups. Induction prompts are `BOS A A[:-1]` with a seeded distinct-token pattern, scored by target log probability in nats; it is a development probe. The paper tasks are prepared from the checksummed official supplement (downloaded once to ignored `artifacts/tigges-2024-source/`) and retokenized per model:
- **IOI** uses the source generator with its `ABB->ABA, BAB->BAA` corruption. **Pronouns** use the released pairs. Both score a logit difference, with clean labels kept for corrupt and patched runs.
- **Greater-than** uses the full-vocabulary probability of suffixes above the clean year minus those at or below it.
- **SVA** uses the probability mass of agreeing minus disagreeing verb forms. It reports both number directions, and its candidate groups are unequal in size.

Replacements are separate from scopes:
- **Zero.**
- **Mean:** a per-position mean over a calibration split that never shares a prompt with evaluation, with per-position coverage recorded. `mean_global` is a separately labeled condition.
- **Donor:**
  - matched counterfactual, in noising or denoising direction;
  - seeded resampling of an equal-length, never-self donor.

Every record keeps raw clean/corrupt/patched scores. Recovery `(patched - corrupt) / (clean - corrupt)` is reported as undefined when the gap is negligible, and values outside [0, 1] are kept. Activation propagation is the masked cosine similarity, relative L2 change and zero-norm status at every observed component.

Runs write `manifest.json`, `resolved.yaml`, `dataset.json` (sample, calibration and donor manifests), `inventory.json`, chunked checksummed shards `shards/*.zip` (schema `fresh-reference-v2`: JSON behavior plus float32 activation arrays), `similarities.csv` (mean per-example cosine) and `behavior.json`. Resume verifies code, config, model and dataset identities, input and shard hashes, and the work plan. Example batches align with shards, so resumed outputs are bit-identical. The optimized backend (`execution.backend=optimized`, the default in sweep presets) reuses clean and corrupt caches per example batch. It runs independent interventions in separate batch slices and agrees with the serial reference within FP32 tolerance.

To validate a model adapter against the source Hugging Face model's clean logits, run `poetry run -- python scripts/check_clean_adapter.py --disable-optional-vision --model EleutherAI/pythia-14m --revision SHA --output runs/adapter-check.json`. The checkpoint must already be in `models/hf-cache`. See [scientific definitions](docs/scientific-definitions.md) for the versioned graph, metric and storage conventions.

**OLMo 2 (second family, Hugging Face forward-hook adapter).** OLMo 2 runs through a separate adapter that registers forward hooks on the native `transformers` modules, because the pinned TransformerLens baseline has no OLMo support. No dependency change is needed: the pinned `transformers==4.56.1` already ships `Olmo2ForCausalLM`, and the Pythia TransformerLens adapter is left untouched. The adapter uses the reduced `hf-olmo2-sites-v1` inventory (embedding, q/k/v, attention output, and feed-forward components; no rotary or positional-embedding sites) with the same head/feature/sequence axis conventions as the Pythia adapter, so tasks, replacements, metrics and graph construction are unchanged. OLMo 2 checkpoint branches are named `stage{N}-step{M}-tokens{T}B`; the first campaign uses the 1B stage-1 trajectory, then 7B. Once merged, sweeps follow the same CLI as Pythia with `model=olmo2_1b` (then `model=olmo2_7b`), after validating the adapter against the source model's clean logits with `scripts/check_clean_adapter.py --model allenai/OLMo-2-0425-1B`. This capability currently lives on branch `olmo-hf-adapter` (worktree `/exa/projects/TasCN/nnets-transformer-olmo`) and is merged only after the running Pythia 12B sweep finishes; no OLMo 2 results exist yet.

The test suite needs no model downloads. It uses the locally cached Pythia-14M tokenizer and the supplement for the paper-task checks, and skips them if those are absent. The dashboard browser check needs `--with dashboard-test` and Chrome. Fixture artifacts are kept under ignored `artifacts/`.

**Process logs**

Every command above writes timestamped `console.log`, `events.jsonl`, an atomic live `status.json` and `invocation.json` under `logs/JOB_ID/ATTEMPT_ID/`. These record warnings, exceptions, exit codes, progress counters and resume commands, and distinguish last actual progress from heartbeat. Each invocation gets a new attempt directory, and logs never authorize reusing scientific artifacts. Follow a running job with `tail -F logs/JOB_ID/ATTEMPT_ID/console.log`, or use the dashboard's **Run status / logs** tab. Wrap any other command for the same structured capture:

```bash
poetry run -- python -m nnets_transformer.observability --job-id validation -- \
  python -u -m unittest discover -s tests -v
```

`--artifact-root PATH`, `--resume-command TEXT` and `--previous-attempt PATH` record job context. `--log-root PATH` and `--heartbeat-seconds SECONDS` control log placement and liveness updates. YAML `logging.*` settings configure levels, timezone, intervals, rotation and telemetry.

**Interpreting results**

Each similarity matrix has intervened sources as rows and observed targets as columns. Influence strength is `1 - cosine_similarity`. Graphs (`influence-v2`) keep admissible source/target pairs strictly below a similarity threshold, keep isolated inventory nodes, order components by architecture reachability, and use the separate positive distance `1 / (strength + epsilon)` for shortest paths. The influence graph measures propagated sensitivity to component or head replacement; it does not isolate individual causal paths. Upper-tail graph positions are descriptive structural roles, not validated functional mechanisms.

**Archived results**

The original fixed-passage workflow (`main.py`, `graphs.py`, `cn_figures.py`, `graph_analysis.ipynb` and the historical reference tooling) was removed from the working tree on 16 October 2026; it remains in Git history at commit `850411f`. Its local outputs are under the ignored `artifacts/legacy-results/`: `ablation_data/`, the notebook pickles, `induction_data.json`, `loss_data.json`, figures, the `analysis*` directories and early reference runs. `python -m nnets_transformer.dashboard import-legacy` makes them browsable, with their legacy semantics labeled.

**What belongs in Git**

Keep source code, experiment/configuration files, documentation, small curated text inputs/fixtures, `pyproject.toml`, `poetry.lock`, `poetry.toml`, and `.python-version` eligible for version control. The lockfile preserves the dependency resolution used to reproduce experiments; do not regenerate it incidentally.

[.gitignore](.gitignore) excludes generated runs/results, logs and monitoring state, analysis exports/figures, downloaded datasets/models, caches, model weights, serialized tensors/tables, archives, and local environment/tool state. Generated directory rules are anchored to the repository root so future source packages such as `src/nnets_transformer/analysis/` and `src/nnets_transformer/models/` stay visible. Curated CSV/JSON/JSONL fixtures under source/configuration/test directories remain eligible.

Notebooks, if added, should be committed with outputs cleared. Keep downloaded inputs and generated exports under the designated ignored directories and record reproducible generators, seeds, versions and source hashes in tracked configuration/documentation.

**Planned expansion**

| Axis | Initial direction |
|---|---|
| Configuration | Composed YAMLs with validated model, task, replacement, scope, metric, and resource settings |
| Intervention scopes | Existing whole-component and individual attention-head interventions, applied across all sequence positions |
| Models | Pythia scaling and training-seed replication (TransformerLens adapter), followed by OLMo 2 checkpoint trajectories via a Hugging Face forward-hook adapter |
| Replacements | Zero, calibrated mean, unrelated dataset donors, and matched counterfactual donors |
| Tasks | Induction plus the four Tigges et al. tasks: IOI, gendered pronouns, greater-than, and SVA; optional Appendix E benchmarks and later recall tasks |
| Performance | Baseline reuse, selective caching, vectorized metrics, independent intervention batching, and validated BF16 execution |
| Artifacts | Immutable revision manifests, per-example measurements, resumable shards, and analysis independent of inference |
| Logging | Persistent console/event logs, live status and progress, error/resume history, and a dashboard log panel |
| Interactive dashboard | CPU-only exploration of saved graph metrics across checkpoints, component/role views, run comparisons, and exportable selections |

These tasks can be scored with forward inference without training or autoregressive generation. Patching still requires baseline, donor/reference, and intervened forwards. Gradient attribution patching requires a separate backward-capable execution path.

The pilot preset (`+experiment=pilot`) uses Pythia 14M, 160M, and 1B at 12 checkpoints. The paper-sized task preset uses 70 IOI, 70 pronoun, 200 greater-than, and 200 SVA examples; smaller development subsets are labeled separately. The [paper task/scoring specification](docs/tigges-2024-task-protocols.md) records the formulas and appendix details: IOI/pronouns use logit differences, while greater-than/SVA sum full-vocabulary probabilities over answer groups. It also describes optional head diagnostics and SciQ/PIQA/WinoGrande/ARC Easy evaluations. The [full plan](docs/experiment-expansion-plan.md) gives module boundaries, an illustrative YAML, method definitions, optimization priorities, and validation criteria. So far only bounded validation runs and timing cells have been executed; the pilot sweeps themselves have not been run.

The dashboard is implemented (launch commands above). See [dashboard milestones T09–T12](docs/experiment-expansion-plan.md) and the [detailed dashboard design](docs/dashboard-plan.md).
