# Phases-first plan

Branch `phases-first`, from `expand` at `4ca304d`. **Status, 29 December 2026: step 1 done, repeated with the user's rule (version 2); step 2 not started.** Keep this file updated: tick a step when it is finished and add its result below.

## Question
Can the graph topology and hub metrics describe training? A clear "no" is also a finding.

## Why phases first
Regressions of the score on graph metrics explain almost nothing on held-out checkpoints, with or without phases. They only ask whether metrics follow each checkpoint-to-checkpoint change. A metric could still differ before, during and after a task is learned. So: find the phases from performance alone, then describe the graph in each. No time-series fit is needed inside a phase.

## Fixed choices
- **Configuration:** `mean/noising/global-valid-position-mean-v1`, threshold 0.9, P(correct); 5 tasks and 10 Pythia sizes. The six degraded 12B checkpoints stay out.
- **Phases use the score only,** never a graph metric; otherwise metrics would differ between phases by construction.
- **Rule** (`src/nnets_transformer/phases/rule.py`, version 2, user decision of 29 December 2026):
  - **Flat beginning:** the 10 checkpoints up to step 256.
  - **Start of learning:** the first of 5 checkpoints in a row that lie significantly above the flat beginning (99% prediction limit, one-sided).
  - **Learned:** the median score from the start on is above that same threshold.
  - **Added to the user's rule:** a rise must be at least 0.01, because induction is almost exactly 0 at first and any tiny rise would be significant; and the rise ends ("settled") at 90% of the way to the final level.
- **Strong rise:** the median rises by at least 0.1. Reported next to "learned". This limit was set after looking at the score curves, but before looking at any graph metric by phase.

## Steps
- [x] **1. Feasibility:** checkpoints per phase in the 50 settings.
- [ ] **2. Fix the test in advance:** short list of non-duplicate metrics, null and controls.
- [ ] **3. Describe the phases:** level, trend and volatility of each metric, with size, direction and consistency.
- [ ] **4. Hubs:** turnover, composition by component type, and which components stay hubs.
- [ ] **5. Robustness:** the other flat windows and levels, trend + volatility cuts, then other thresholds, replacements and scores.
- [ ] **6. Paper:** rewrite the research questions and report held-out R² beside adjusted R². `paper/main.tex` also still describes the old RBF penalty and log offset.

**A metric describes training** if its change is consistent across settings and beats both the null and the controls.

## Step 1 result
| | Settings |
|---|---|
| Learned, strong rise | 33 |
| Learned, weak rise | 13 (all 10 of SVA; 14M gendered pronoun, 31M induction, 70M IOI) |
| Starts, but the median falls back | 1 (31M greater-than) |
| Never starts | 3 (14M and 31M IOI, 14M greater-than) |

- **Checkpoints, median of the 46 learned:** 11.5 flat, 9 rising, 128 settled. At least 5 rising in 32 of 46 (21 of the 33 strong ones).
- **The start is stable.** Flat windows to step 64 or 128 and a 5% level change at most one start; a window to 512 changes 5 and a 0.1% level changes 4, each by one checkpoint. All give the same 46 learned settings.
- **The minimum rise matters:** without it 18 starts change, mostly to one checkpoint earlier, and 31M greater-than counts as learned with a rise of 0.006.
- **Same order in all seven models from 160M up:** induction and gendered pronoun at step 1,000 or earlier, greater-than at 2,000, IOI at 3,000 (4,000 for 160M).
- **Limits:** the flat phase is nearly all unevenly spaced checkpoints close to initialization. Starts of different tasks are only 1 to 3 checkpoints apart. The test treats the flat checkpoints as independent, although consecutive ones are similar.

Version 1 (10% to 90% of the gain) is in `feasibility_rule1.csv`; it was dropped because one late dip could move the end of learning by tens of thousands of steps.

## Proposed for step 2 (not yet agreed)
1. Compare flat with settled in the learned settings, and describe the rise where it has at least 5 checkpoints. Report strong and weak rises separately.
2. Use **tasks of the same model** as the main control: if a metric tracks learning, it changes at each task's own start, not at the same step for all tasks.
3. Settings that never start or fall back are too few (4, all 31M or smaller) to serve as the only control.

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
- **29 December 2026, rule version 2:** significance-based start; feasibility repeated, dashboard and tests updated. Log `logs/phases-feasibility/20261229T111643-ca78a4c8e9/`.
- **29 December 2026:** branch, rule version 1, tests, feasibility check and first dashboard page. Results: `artifacts/phases-first-20261229/feasibility_rule1.csv` in the main checkout; log `logs/phases-feasibility/20261229T110614-3dfe9639aa/`.
- **Earlier evidence** (main checkout): `artifacts/trend-phases-20261229/README.md` and `artifacts/split-vs-whole-20261229/README.md`.
