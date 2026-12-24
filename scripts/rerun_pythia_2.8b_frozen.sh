#!/usr/bin/env bash
# Re-run the pythia-2.8b checkpoints that silently evaluated the final/`main` weights instead of their
# requested per-step revision (see docs/handoff-pythia-2.8b-investigation.md). Those "frozen" cells have
# byte-identical outputs across distinct steps; every step < 66000 is affected, so the whole early
# learning curve is wrong. The 68 correctly-loaded steps (odd-thousands >= 66000) are kept.
#
# The frozen cells' artifacts are NOT reusable: every one holds the final/`main` model's evaluation (the
# bug), not that step's real result — so they must be recomputed. The 68 correct (live) steps are left
# untouched. Rather than hard-delete, this MOVES the frozen dirs to a quarantine folder (reversible, and
# lets you diff old vs new weight fingerprints to confirm the re-run actually loaded different weights).
#
# The frozen set is DERIVED from the exported data (the dominant clean_score cluster), not hard-coded, so
# this stays correct even if the exact list shifts. Dry-run by default; pass APPLY=1 to move+clear.
#
#   scripts/rerun_pythia_2.8b_frozen.sh            # dry run: list frozen steps + what would be moved
#   APPLY=1 scripts/rerun_pythia_2.8b_frozen.sh    # clear 2.8b HF cache + quarantine frozen step dirs
#
# After APPLY, resubmit on a GPU node (the resumable sweep recomputes only the deleted cells):
#   MODELS="EleutherAI/pythia-2.8b" scripts/submit_full.sh        # Slurm
#   # or interactively inside tmux on a compute node:
#   MODELS="EleutherAI/pythia-2.8b" scripts/run_everything.sh
#
# Validate when it finishes (docs handoff "Acceptance check"):
#   - induction clean_score at step0 must drop to ~-12 (was -1.17)
#   - the 86 identical output hashes / weight fingerprints must become all-distinct
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_env.sh

MODEL_SLUG=pythia-2.8b
RUNS_ROOT="${OUTPUT_ROOT:-runs/full}/$MODEL_SLUG"
QUARANTINE="${OUTPUT_ROOT:-runs/full}/$MODEL_SLUG.frozen-quarantine"
EXPORT_CKPTS="${EXPORT_ROOT:-exports/full}/$MODEL_SLUG/induction/checkpoints.parquet"
HF_CACHE="${HF_CACHE_DIR:-models/hf-cache}/models--EleutherAI--$MODEL_SLUG"
APPLY="${APPLY:-0}"

[ -f "$EXPORT_CKPTS" ] || { echo "missing $EXPORT_CKPTS — export 2.8b first"; exit 1; }

# Frozen steps = those whose clean_score equals the dominant (final-model) value shared across many steps.
FROZEN=$(python - "$EXPORT_CKPTS" <<'PY'
import sys, pyarrow.parquet as pq
t = (pq.read_table(sys.argv[1], columns=["step", "clean_score"]).to_pandas()
       .drop_duplicates("step").sort_values("step"))
dom = t.clean_score.round(6).value_counts().index[0]          # final/`main` score, shared by frozen steps
frozen = t[t.clean_score.round(6) == dom].step.tolist()
print(" ".join(f"step{s}" for s in frozen))
PY
)
N=$(echo "$FROZEN" | wc -w)
echo "Frozen (to re-run): $N steps"
echo "$FROZEN" | tr ' ' '\n' | pr -5 -t -w 100 || echo "$FROZEN"
echo
echo "HF cache to clear  : $HF_CACHE"
echo "Run dirs to move   : $RUNS_ROOT/<step>/  ->  $QUARANTINE/<step>/  (reversible; ~95M each)"

if [ "$APPLY" != 1 ]; then
    echo
    echo "Dry run. Re-invoke with APPLY=1 to quarantine the above, then resubmit the 2.8b sweep (see header)."
    echo "To undo later: mv $QUARANTINE/* $RUNS_ROOT/ && rmdir $QUARANTINE"
    exit 0
fi

echo
echo "APPLY=1: clearing HF cache and quarantining frozen run directories…"
# Force fresh downloads of the true per-step revisions (the stale `main` snapshot cannot be reused).
rm -rf "$HF_CACHE"
mkdir -p "$QUARANTINE"
for ck in $FROZEN; do
    [ -e "${RUNS_ROOT:?}/$ck" ] && mv "$RUNS_ROOT/$ck" "$QUARANTINE/$ck"
done
# Drop the model-level sweep manifest so the next run replans cleanly (per-cell completion still gates work).
[ -f "$RUNS_ROOT/sweep.json" ] && mv "$RUNS_ROOT/sweep.json" "$QUARANTINE/sweep.json"
echo "Moved $N frozen step dirs to $QUARANTINE (kept for before/after verification; delete once confirmed)."
echo "Done. Resubmit on a GPU node: MODELS=\"EleutherAI/pythia-2.8b\" scripts/submit_full.sh"
