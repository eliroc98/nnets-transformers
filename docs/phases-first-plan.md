# Phases-first plan

Branch `phases-first`, from `expand` at `4ca304d`. **Status, 29 December 2026: step 1 done; waiting for a decision before step 2.** Keep this file updated: tick a step when it is finished and add its result below.

## Question
Can the graph topology and hub metrics describe training? A clear "no" is also a finding.

## Why phases first
Regressions of the score on graph metrics explain almost nothing on held-out checkpoints, with or without phases. They only ask whether metrics follow each checkpoint-to-checkpoint change. A metric could still differ before, during and after a task is learned. So: find the phases from performance alone, then describe the graph in each. No time-series fit is needed inside a phase.

## Fixed choices
- **Configuration:** `mean/noising/global-valid-position-mean-v1`, threshold 0.9, P(correct); 5 tasks and 10 Pythia sizes. The six degraded 12B checkpoints stay out.
- **Phases use the score only,** never a graph metric; otherwise metrics would differ between phases by construction.
- **Rule** (`src/nnets_transformer/phases/rule.py`, version 1): the starting level is the median score up to step 512, and the final level is the median of the last 10 checkpoints. Learning runs from 10% to 90% of the gain, on a running median of 5 checkpoints.
- **Kinds:** learned (gain of at least 0.1), small gain (0.02 to 0.1), not learned, and lost (over half of the best gain is gone at the end). These limits were set after looking at the score curves, but before looking at any graph metric by phase.

## Steps
- [x] **1. Feasibility:** checkpoints per phase in the 50 settings.
- [ ] **2. Fix the test in advance:** crossing rule, short list of non-duplicate metrics, null and controls.
- [ ] **3. Describe the phases:** level, trend and volatility of each metric, with size, direction and consistency.
- [ ] **4. Hubs:** turnover, composition by component type, and which components stay hubs.
- [ ] **5. Robustness:** 5% and 95% limits, trend + volatility cuts, then other thresholds, replacements and scores.
- [ ] **6. Paper:** rewrite the research questions and report held-out R² beside adjusted R². `paper/main.tex` also still describes the old RBF penalty and log offset.

**A metric describes training** if its change is consistent across settings and beats both the null and the controls.

## Step 1 result
| Kind | Settings |
|---|---|
| Learned | 33 |
| Small gain | 10 (all of SVA) |
| Not learned | 4 (14M and 31M, on greater-than and IOI) |
| Lost | 3 (14M gendered pronoun, 31M induction, 70M IOI) |

The 33 learned settings, by how a crossing is read:

| Crossing | Median checkpoints before / during / after | At least 5 in all three phases | At least 5 before and after |
|---|---|---|---|
| stays above to the end | 12 / 9 / 127 | 21 | 33 |
| stays above for 5 checkpoints | 12 / 7 / 129 | 17 | 33 |
| first time above | 12 / 4 / 133 | 16 | 33 |

- **Before against after is possible in all 33; the learning phase only in about half.**
- **"Stays above to the end" is fragile:** in 9 of 33 settings a late dip moves the end of learning by more than 10,000 steps (for example 1.4B induction, from 3,000 to 97,000).
- **"Before" is nearly all early checkpoints.** 11 of its median 12 are at steps 0 to 512, which are unevenly spaced and close to initialization.
- **Timing hardly varies:** learning starts between steps 1,000 and 5,000 in all 33. Placing the phases at random times is therefore a weak test, because no later period resembles "before".
- **Controls are few and small:** the 7 not learned or lost settings are all 70M or smaller, so they are confounded with size.

## Proposed for step 2 (not yet agreed)
1. Read crossings as "stays above for 5 checkpoints"; report the other two as checks.
2. Compare before with after in all 33 settings, and describe learning only in the 17 where it has 5 checkpoints.
3. Use **tasks of the same model** as the main control. A model often learns tasks at different steps (1B: induction from 1,000, IOI from 3,000). If a metric tracks learning, it should change at each task's own time, not at the same step for all tasks.
4. Keep SVA apart as a weak-change group.

## New dashboard
Written from scratch in `src/nnets_transformer/phases/`; it shares only the read-only `Repository` and its loading helpers with the RQ dashboard. One question per page, one fixed configuration, no menu of methods.

- [x] **When is each task learned?** Phases of every model, and the score curve behind them.
- [ ] **What does the graph do in each phase?** After step 3.
- [ ] **Do the same components stay hubs?** After step 4.
- [ ] **Does it hold elsewhere?** After step 5.

## Commands
From this worktree. `MAIN` is the main checkout, which holds the exports, results and environment:

```bash
MAIN=../nnets-transformers; export PYTHONPATH=src
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases feasibility --exports $MAIN/exports/full --output $MAIN/artifacts/phases-first-20261229 --log-root $MAIN/logs
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases serve --exports $MAIN/exports/full --log-root $MAIN/logs   # http://127.0.0.1:8060
$MAIN/.venv-dashboard/bin/python -m unittest tests.test_phases -v
```

## Log
- **29 December 2026:** branch, rule, tests, feasibility check and first dashboard page. Results: `artifacts/phases-first-20261229/feasibility.csv` in the main checkout; log `logs/phases-feasibility/20261229T110614-3dfe9639aa/`.
- **Earlier evidence** (main checkout): `artifacts/trend-phases-20261229/README.md` and `artifacts/split-vs-whole-20261229/README.md`.
