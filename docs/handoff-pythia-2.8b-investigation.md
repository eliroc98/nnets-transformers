# Handoff — investigate pythia-2.8b's constant `clean_score`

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
