# Handoff — investigate pythia-2.8b's constant `clean_score`

**Status:** RESOLVED (root cause found 2026-12-24). Artifact confirmed upstream in the raw runs, not
export. See **## FINDINGS** below. Fix decision pending user go-ahead (re-run 86 cells vs. quarantine).
Original investigation brief kept beneath for reference.

---

## CORRECTED ROOT CAUSE (2026-12-24, serubu03) — supersedes the cache-race hypothesis below

The wrong weights are served **by the Hugging Face Hub itself** under the correct per-step commits; a
local cache race is not needed to explain them, and clearing the cache does **not** fix them (verified:
a fresh-cache re-run on serubu03 downloaded the same stale file for step0/step1/step4 and was stopped).

- 2023: every `stepN` branch of `EleutherAI/pythia-2.8b` was a copy of `main` (commit `2a259cdd`,
  `model.safetensors` sha256 `ab496f1c…`, `pytorch_model.bin` `36f0f93d…`).
- Feb 2026: EleutherAI repaired branches in three ways, leaving the stale `main` files in most of them:
  - **"Restore checkpoint step N with optimizer state"** (36 branches, step0–step25000): genuine weights
    added as `model-0000{1,2}-of-00002.safetensors` shards, but the stale `model.safetensors` and stale
    `pytorch_model.bin` remain.
  - **"Restore pytorch_model.bin at stepN"** (37 branches: 27000–52000, 55000, 60000, 65000 and the
    round 70000…140000): genuine unique `pytorch_model.bin`, but the stale `model.safetensors` remains.
  - **"Add HF format checkpoint for stepN"** (78 branches): single unique `model.safetensors` + `.bin`.
    These include the 68 odd-thousand "live" steps ≥ 66000 (correct). But 9 of them (54000, 56000–59000,
    61000–64000) carry the *same* file (`462f2b96…`) as step143000, so they hold no genuine per-step weights.
  - **Never repaired** (3 branches: 26000, 53000, 103000): still `2a259cdd`.
- Our loader picks the stale file: `download_patterns` (`models/checkpoints.py:49`) prefers any
  `*.safetensors` over `.bin`, and transformers/TransformerLens prefers a single `model.safetensors` over
  shards. So the 73 repaired-with-stale-leftovers branches load `main` = final weights.
- step0 (stale `ab496f…`) and step143000 (`462f2b…`, a different file size/format) produced byte-identical
  outputs in the cluster run, so both files hold the final weights: **step143000 is genuine**, and `main`
  is the final model.

Recoverability of the 86 frozen steps from the Hub as it stands: **73 recoverable** (36 from shards, 37
from `pytorch_model.bin`), **12 not recoverable** (26000, 53000, 103000, 54000, 56000–59000,
61000–64000: no genuine per-step file exists), and step143000 is already correct. Full per-branch
survey: `logs/rerun-2.8b-queue/hub_survey.txt` on serubu03 (ignored path).

Implications: a re-run needs a versioned change to weight-file selection (choose the genuine file per
branch, e.g. ignore a weight file whose sha256 equals the known stale `main` blob, and prefer shards
or `.bin` when present), plus validation (step0 in the untrained band, distinct `weights_fingerprint`s).
The 12 unrecoverable steps should be excluded with a documented reason (as with pythia-12b step50000).
`scripts/rerun_pythia_2.8b_frozen.sh`'s "clear cache" premise is insufficient on its own. Other Pythia
sizes should be surveyed for the same Hub pattern.

Serubu03 state: no sweep is running; partial outputs of the stopped attempts are in
`runs/rerun-gpu{0,1}/` (no completed cells; contaminated by stale weights, discard), caches in
`models/hf-cache-gpu{0,1}/`, logs in `logs/rerun-2.8b-gpu{0,1}{.log,/}`. Project env on serubu03:
`.venv` (pyenv Python 3.11.1, installed from the unchanged `poetry.lock`); the activation equivalent of
`cluster_env.sh` is `logs/rerun-2.8b-queue/env.sh`.

### Fix implemented and re-run launched (2026-12-24, serubu03)
- **Code (committed on `expand`):** `models/checkpoints.py` adds `hub-weights-v2` selection
  (`choose_weight_set`/`select_weights`; `download_patterns` now fetches only the chosen set).
  `models/transformer_lens.py` loads the source model from a staging dir holding only config + the chosen
  files, passes it to TransformerLens as `hf_model`, emits `weight_selection` (plus a WARNING
  `weights_match_main` event when nothing differs from `main`), and records `weight_selection` in
  provenance. Tests: `tests/test_weight_selection.py` (6 pass). Full suite 102/103; the one failure is the
  Selenium dashboard UI test (unrelated).
- **GPU validation** (`logs/rerun-2.8b-queue/validate_weights_v2.{py,json}`, log
  `logs/validate-weights-v2/20261224T121214-668ddd2ed1/`): step0 shards, loss 10.95 (untrained band);
  step30000 `.bin`, loss 3.23; step66000 and step143000 single safetensors as before. TL-vs-source max
  abs logit diff ≤ 8.1e-4 (fp32). step0 and step1 share a fingerprint **genuinely**: all 388 tensors are
  bit-identical (learning rate 0 on the first step), while step2/step4/step1000 differ from step0 by
  relative L2 2.4e-6 / 3.5e-5 / 0.19. The post-sweep distinct-fingerprint check must allow step0 = step1.
- **Re-run of the 73 recoverable steps** (started 12:43, both H100s, supervised by
  `logs/rerun-2.8b-queue/supervise.sh`, which restarts on 30-min stalls and resumes):
  GPU 0 `v2-a` = `ck-v2-a.txt` (37 steps) → `runs/rerun-v2-a/`, cache `models/hf-cache-v2-a/`, log
  `logs/rerun-2.8b-v2-a.log` + `logs/rerun-2.8b-v2-a/<attempt>/`; GPU 1 `v2-b` = `ck-v2-b.txt` (36 steps)
  → `runs/rerun-v2-b/`, likewise. Resume either half with
  `setsid nohup logs/rerun-2.8b-queue/supervise.sh <gpu> v2-<a|b> logs/rerun-2.8b-queue/ck-v2-<a|b>.txt >> logs/rerun-2.8b-v2-<a|b>.log 2>&1 &`.
  Stop it with `kill -INT <supervisor pid>`.
- **After completion:** copy `runs/rerun-v2-{a,b}/pythia-2.8b/step*` to the cluster, replacing the
  quarantined frozen steps, then export there. Exclude the 12 steps in
  `logs/rerun-2.8b-queue/unrecoverable.txt` with a documented reason. Do not pull this commit into the
  cluster checkout until its 12b sweep finishes (hashed `models/` sources). Discard `runs/rerun-gpu{0,1}/` and caches
  `models/hf-cache-gpu{0,1}`/`-validate` (stale or validation-only).

### Re-run completed and packaged (2026-12-26, serubu03)
- **Both halves finished** (exit 0, 0 failed cells, no warnings): `v2-a` 1,036 cells / 23.1 h, `v2-b` 1,008
  cells / 22.3 h; 73 steps x 5 tasks, all 2,044 manifests `completed`.
- **Acceptance checks passed** (from the cell manifests; rotated `events.00000N.jsonl` segments hold the
  events): all 73 steps have a `weights_fingerprint`, consistent within each step and distinct across steps
  except step0 = step1 (bit-identical weights, expected); all use `hub-weights-v2` (36 sharded safetensors,
  37 `.bin`), none matches `main`. step0 induction clean_score -10.99 (was -1.17); 72 distinct induction
  scores across 73 steps; curve now shows the untrained plateau (about -11 to step512) then about -1.2
  from step2000; IOI/pronoun/greater-than/SVA rise from about 0 as expected.
- **Package for the cluster:** `artifacts/rerun-2.8b-v2/` (ignored) holds `pythia-2.8b-rerun-v2.tar.gz`
  (4.7 GB, layout `pythia-2.8b/stepN/...`), its `.sha256`, `MANIFEST.json` (per-step fingerprint, weight set,
  commit) and `unrecoverable.txt`. Built by `logs/rerun-2.8b-queue/package_rerun.sh` (log
  `logs/package-rerun-2.8b-v2/20261226T092949-caee7288f6/`).
- **Merge on the cluster** (after its 12b sweep is done and this commit is pulled): copy the four files
  above plus `logs/rerun-2.8b-queue/merge_on_cluster.sh` over, then
  `scripts/rerun_pythia_2.8b_frozen.sh` must already have been applied (frozen steps quarantined), and
  `bash merge_on_cluster.sh <dir>` (dry run: checksum, step list, refuses if any step dir exists) then
  `APPLY=1 bash merge_on_cluster.sh <dir>`, then
  `poetry run python -u scripts/export_results.py --runs runs/full --exports exports/full --model pythia-2.8b`.
  The merge script was tested against a simulated layout (dry run, apply, refuse on re-apply).
- **Open items:** (1) the 12 steps in `unrecoverable.txt` remain only in the quarantine with final-model
  data; they must be excluded from export/dashboard with this reason. (2) The cluster quarantine also moved
  `runs/full/pythia-2.8b/sweep.json`; check whether the export or a later resume needs it before relying on
  the live dir. (3) After the merge is verified, delete `runs/rerun-gpu{0,1}`, `runs/rerun-v2-{a,b}` and the
  `models/hf-cache-*` directories here (about 65 GB of caches).

## FINDINGS (2026-12-24)

### What the data shows (reproduced, read-only)
- The "constant" trajectory is **86 of 154 checkpoints sharing a byte-identical score** (not literal
  single value — the other 68 differ). For `induction@0.7/donor-noising-resample`: step0 == step143000
  == `-1.172263`, and 86 steps carry that exact value. **Identical signature in all 5 tasks** (ioi,
  gendered_pronoun, greater_than, sva): exactly 86 frozen steps each, and `step0 == final` byte-for-byte.
- **Frozen set** = every step ≤ 65000 (incl. the log-spaced 0…512) ∪ {70000, 80000, …, 140000} ∪
  {103000, 143000}. **Live set** = the odd-thousand steps 66000–142000 (68 of them).
- Crucially, **every step < 66000 is frozen**, so the entire early learning curve is overwritten. The
  68 live steps are all ≥ 66000, where the true score legitimately already sits at ~−1.2 — which is why
  even the "good" part of the trajectory looks flat.

### Root cause: wrong weights loaded, upstream (NOT export)
Definitive proof it is the raw runs: the frozen steps have **byte-identical output artifacts**, not just
`clean_score`. `runs/full/pythia-2.8b/{step0,step26000,step143000}/induction/*/manifest.json` all record
the same `output_hashes` for `similarities.csv` (`f9fe69d5…`) and `behavior_measurements.parquet`
(`f69e4455…`); live steps (66000, 67000) have distinct hashes. Byte-identical component **and** behavior
outputs across three different checkpoints is only possible if the **same model weights were loaded and
evaluated** for all of them. Export (`analysis/export.py`) faithfully passed through distinct per-step
`model_revision`/`checkpoint`/`tokens_seen`; it is not the source.

The leading hypothesis in the original brief (collapsed revision *resolution*) is **only partly right**:
- The manifests do carry mostly-distinct per-step revisions, and `resolve_revisions`
  (`models/checkpoints.py:32`) is sound — but one commit `2a259cdd…` is reused across steps
  26000/53000/103000 (all frozen), so resolution/caching was corrupted for the frozen cells too.
- The real failure is in the **loader honoring `revision`**:
  `HookedTransformer.from_pretrained(config.id, revision=config.revision, cache_dir=…)` at
  `models/transformer_lens.py:137` does its *own* internal weight download. The explicit
  `snapshot_download(... revision ...)` two lines above (`:130`) materialises the correct snapshot but its
  `model_path` is **never used** for the actual load — so if TL's internal resolution drops `revision`
  (version-dependent for parallel-attn Pythia), it silently loads `main` (= final step143000). The frozen
  runs all loaded the same final/`main` weights ⇒ identical outputs. `resolved.yaml` for the frozen cells
  requests the correct distinct revision, confirming the divergence is below config, in the load path.

### Why only pythia-2.8b, and why 86 not 154
The frozen/live split is the signature of a **broken first pass + partial correct re-run** (consistent
with, though not timestamp-proven — manifest `attempts` carry no usable timestamps): a first pass computed
the ≤65k + round-10k cells under the buggy loader (loaded `main`), those outputs were then treated as
"done" by the idempotent shard cache, and a later pass (corrected loader / TL version) only executed the
never-before-run odd-thousand cells 66000+. Other sizes ran entirely under the corrected path and show
the proper −12→−1 climb. (The exact HF/TL-version trigger isn't recoverable from the static artifacts —
only the effect is.)

### Fix decision — recommend RE-RUN, not quarantine
The data is recoverable and quarantine would discard a whole model size (and specifically the early
learning curve, the scientifically interesting part). Recommended:
1. **Add a loader guard** so this can never silently recur: after load, assert the model actually matches
   the requested revision — e.g. fingerprint a weight tensor and require it to differ across steps, or a
   cheap sanity gate that step0 scores in the untrained band. Prefer loading from the explicit
   `model_path` from `snapshot_download` (:130) rather than re-resolving via `config.id` in TL.
2. **Re-run the 86 frozen cells**: pythia-2.8b × 86 frozen steps × 5 tasks × 6 replacements, with HF cache
   for 2.8b cleared first so the stale `main` snapshot can't be reused. Validate by confirming step0
   `clean_score` drops into the untrained band (~−12 for induction) and the 86 identical hashes diverge.
3. Keep the dashboard quarantine / data-quality note until the re-run lands, then drop it.

### Status of the fix (user chose RE-RUN, 2026-12-24)
- **Loader guard — DONE.** `models/transformer_lens.py` now computes a deterministic
  `_weights_fingerprint(model)` (strided hash of `W_E`/`W_U`/first-attn-`W_Q`/last-`mlp.W_out`) at load,
  emits a `weights_fingerprint` job event, and records it in provenance. Identical fingerprints across
  steps now make this failure machine-detectable (post-sweep: assert all steps differ). Note the 68 live
  steps prove the *current* code already honors `revision` — the frozen cells came from a corrupted
  first-pass cache state (`sweep.evict_checkpoint_cache=true` prefetch/evict is the suspect), so clearing
  the 2.8b HF cache before the re-run is the operative fix; no risky change to the TL load path was made.
- **Re-run — PREPARED, not launched** (needs a GPU node; must not run on login2ng). `scripts/
  rerun_pythia_2.8b_frozen.sh` *derives* the 86 frozen steps from the exported dominant-score cluster
  (dry-run by default; `APPLY=1` clears `models/hf-cache/models--EleutherAI--pythia-2.8b` and deletes the
  86 frozen `runs/full/pythia-2.8b/step*/` dirs — their whole artifact set is wrong, not just
  clean_score). Then resubmit `MODELS="EleutherAI/pythia-2.8b" scripts/submit_full.sh`; the resumable
  sweep (`completed()` gates on each cell's `manifest.json` state) recomputes only the deleted cells and
  re-exports. The 68 live cells are untouched.
- **Acceptance check after re-run:** induction `clean_score` at step0 drops to ≈ −12 (was −1.17) and the
  per-step `weights_fingerprint` / `output_hashes` become all-distinct.

### Reproduce commands used
Read-only, light (checkpoints.parquet is 138 KB; safe even under the 2 GiB login2ng cgroup cap):
```python
import pyarrow.parquet as pq
t = pq.read_table("exports/full/pythia-2.8b/induction/checkpoints.parquet",
    columns=["step","clean_score"]).to_pandas().drop_duplicates("step").sort_values("step")
dom = t.clean_score.round(6).value_counts()            # dom value covers 86 steps; step0==final
# proof: compare output_hashes in runs/full/pythia-2.8b/{step0,step26000,step143000}/induction/*/manifest.json
```

---

## Original brief

**Status:** open. Deferred until after the RQ dashboard tabs (now done, commit `49876b0` on branch
`expand`). This note is self-contained so a fresh session can pick it up.

## The problem
In `exports/full/pythia-2.8b/*`, the model's own task score (`clean_score`, the clean run — independent
of component/ablation) is **essentially constant across all 154 training checkpoints**, unlike every
other model size, which starts near its untrained value at step 0 and learns.

Concretely, for `induction` at threshold 0.7, `donor/noising/resample`:

| size | step 0 | final (143000) | min |
|------|--------|----------------|-----|
| pythia-410m | −11.09 | −1.02 | −12.07 |
| pythia-1b | −11.07 | −1.00 | −12.07 |
| **pythia-2.8b** | **−1.17** | **−1.17** | **−1.41** |
| pythia-6.9b | −11.86 | −1.02 | −12.84 |
| pythia-12b | −11.84 | −4.91 | −13.55 |

A random-init step-0 model **cannot** score −1.17 on induction. So this is almost certainly a
**data/export artifact for pythia-2.8b**, not real training dynamics. The user reports the flatness is
visible across the other tasks (ioi/gendered_pronoun/greater_than/sva) in the dashboard too — those have
plausible *value ranges* but their trajectory shape should be re-checked for the same "frozen" pattern.

This is why the dashboard excludes pythia-2.8b from aggregate RQ heatmaps by default and shows a
data-quality note.

## Leading hypothesis
The same checkpoint (likely a late/trained one, or a single cached eval) was evaluated and written for
**every** step of pythia-2.8b — i.e. the checkpoint revision resolution or the behavior-scoring cache
was wrong for this model only. Evidence: step-0 value (−1.17) looks like a *trained* induction score,
and it barely moves.

## How to reproduce (read-only, SAFE)
NEVER run this unshielded on login2ng (2 GiB cap shared with VS Code — it OOM-kills VS Code). Use a
**compute node** or a **memory-capped cgroup**. Footer/metadata reads are light; whole-table
`read_parquet` on `components`/`behavior` is NOT (it expands to ~1–2 GB).

Compute node:
```bash
srun --immediate=30 --account=TasCN --partition=math --gres=gpu:1 --time=00:10:00 --mem=8G --pty \
  bash -lc 'source scripts/cluster_env.sh && python - <<PY
import pyarrow.parquet as pq
for size in ["pythia-410m","pythia-2.8b","pythia-6.9b"]:
    t = pq.read_table(f"exports/full/{size}/induction/checkpoints.parquet",
        columns=["step","threshold","replacement_condition","clean_score"]).to_pandas()
    t = t[(t.threshold==0.7) & (t.replacement_condition=="donor/noising/resample")].sort_values("step")
    print(size, "step0", round(t.clean_score.iloc[0],3), "final", round(t.clean_score.iloc[-1],3),
          "nunique", t.clean_score.round(3).nunique())
PY'
```
If `nunique` is ~1 for 2.8b and large for the others, the frozen-trajectory artifact is confirmed.

## Where to look (root cause)
1. **Checkpoint revision resolution.** `docs/scientific-definitions.md` → "Checkpoints and tokens seen":
   each branch is resolved to an immutable commit before writing. Check whether pythia-2.8b's per-step
   branch→commit resolution collapsed to one commit (e.g. a bad revision map or a HF branch alias).
   Inspect the raw run manifests under `runs/full/pythia-2.8b/<step>/.../manifest.json`
   (`identity.model.model_revision` / `checkpoint` / `step` / `tokens_seen`) — are the revisions
   actually distinct per step?
2. **Behavior scoring/caching.** `metrics/behavioral.py` + the execution runner: was the clean score
   cached and reused across steps for this model?
3. **Export path.** `analysis/export.py::normalize` copies `clean_score` from the raw runs; it is a
   pass-through, so if raw runs are wrong, export is wrong. Confirm whether the artifact is already in
   `runs/full/pythia-2.8b/` (upstream) vs introduced at export.
4. Cross-check `tokens_seen` per step for 2.8b — if those are also constant/duplicated, the checkpoint
   resolution is the culprit.

## Acceptance criteria
- Identify whether the artifact originates in the **raw runs** or the **export**.
- Explain *why* only pythia-2.8b is affected (what's different about its checkpoint set/revisions).
- Decide the fix: re-resolve revisions and re-run the 2.8b evals, or quarantine 2.8b from analysis with
  a documented reason. If re-running, note it is one (model × all tasks × all steps) sweep cell.

## Related
- Memory: `pythia-2.8b-constant-clean-score`, `donor-ablation-empty-graphs`,
  `dashboard-login2ng-safety`, `influence-rq-dashboard-plan`.
- Also compare with the known-good analogue: `pythia-12b/step50000` is a *different* known issue
  (corrupt checkpoint, excluded via `EXCLUDE_CHECKPOINTS=step50000`) — not the same mechanism, but a
  precedent for per-checkpoint upstream problems.