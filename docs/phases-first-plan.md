# Phases-first plan

Branch `phases-first`, from `expand` at `4ca304d`. **Status, 29 December 2026: step 1 done, with rule version 3; step 2 not started.** Keep this file updated: tick a step when it is finished and add its result below.

## Question
Can the graph topology and hub metrics describe training? A clear "no" is also a finding.

## Why phases first
Regressions of the score on graph metrics explain almost nothing on held-out checkpoints, with or without phases. They only ask whether metrics follow each checkpoint-to-checkpoint change. A metric could still differ before, during and after a task is learned. So: find the phases from performance alone, then describe the graph in each. No time-series fit is needed inside a phase.

## Fixed choices
- **Configuration:** `mean/noising/global-valid-position-mean-v1`, threshold 0.9, P(correct); 5 tasks and 10 Pythia sizes. The six degraded 12B checkpoints stay out.
- **Phases use the score only,** never a graph metric; otherwise metrics would differ between phases by construction.
- **Rule** (`src/nnets_transformer/phases/rule.py`, version 3, from the user's decisions of 29 December 2026). No fixed heights or percentages:
  - **Flat beginning:** the 10 checkpoints up to step 256.
  - **Start of learning:** the first checkpoint above the flat beginning from which the score is significantly rising (Mann-Kendall trend test, 1% level, from the beginning of training to 15 checkpoints ahead). Dips are allowed.
  - **End of learning:** the first checkpoint that looks like the ones after it, with no significant trend over the next 10, 20 or 40 checkpoints (5% level each).
  - **Learned:** the median score from the start on, and the final score, are above the flat beginning.
  - The tests allow for neighbouring checkpoints being similar, measured on the last 60 checkpoints.
- **Strong rise:** the median rises by at least 0.1. Only a label, reported next to "learned". It was chosen after looking at the score curves, but before looking at any graph metric by phase.

## Steps
- [x] **1. Feasibility:** checkpoints per phase in the 50 settings.
- [ ] **2. Fix the test in advance:** short list of non-duplicate metrics, null and controls.
- [ ] **3. Describe the phases:** level, trend and volatility of each metric, with size, direction and consistency.
- [ ] **4. Hubs:** turnover, composition by component type, and which components stay hubs.
- [ ] **5. Robustness:** the other levels and windows of the rule, trend + volatility cuts, then other thresholds, replacements and scores.
- [ ] **6. Paper:** rewrite the research questions and report held-out R² beside adjusted R². `paper/main.tex` also still describes the old RBF penalty and log offset.

**A metric describes training** if its change is consistent across settings and beats both the null and the controls.

## Step 1 result
| | Settings |
|---|---|
| Learned, strong rise | 33 |
| Learned, weak rise | 13 (all 10 of SVA; 14M gendered pronoun, 31M induction, 70M IOI) |
| Starts, but does not stay above | 1 (31M greater-than) |
| Never starts | 3 (14M and 31M IOI, 14M greater-than) |

- **Checkpoints, median of the 46 learned:** 11 flat, 13.5 rising, 127 stable. At least 5 rising in 36 of 46 (25 of the 33 strong ones).
- **Start:** between steps 512 and 4,000, except 70M IOI (9,000). IOI starts last in every model that learns it.
- **Which settings are learned hardly depends on the choices:** 45 or 46 in every variant tried.
- **The end is less certain than the start.** It is the point where change is no longer detectable, so it depends on the windows and level: a 1% level moves it by more than 5 checkpoints in 13 of 46 settings, and leaving out the 40-checkpoint window does so in 23. Slow, noisy rises are called stable too early.
- **False starts:** about 10% on simulated scores that never rise but become noisier after the first checkpoints. Version 2 had 15% to 98% on the same kind of data.
- **Limits:** the flat phase is nearly all unevenly spaced checkpoints close to initialization, and starts of different tasks are only a few checkpoints apart.

Earlier versions: 1 (10% to 90% of the gain; one late dip could move the end by tens of thousands of steps) in `feasibility_rule1.csv`; 2 (5 checkpoints above the flat limit, a minimum rise of 0.01, end at 90%) in `feasibility_rule2.csv`.

## Why controls, and proposed step 2 (not yet agreed)
Almost everything in a network changes early in training, so a metric that differs between the flat and the stable phase may only show that the model is no longer untrained. A control is a case where that general change happens but learning of the task does not.

1. **Main control, tasks of the same model.** All tasks share the same weights at every checkpoint, but each has its own graph and its own start. In 1B, induction starts at step 512 and IOI at 3,000. In between, a metric that follows learning should already move in the induction graph and not yet in the IOI graph. One that follows training in general moves in both.
2. **Most useful pairs:** IOI against the other tasks. Most other starts are too close together to tell apart.
3. Compare flat with stable in the learned settings, and describe the rise where it has at least 5 checkpoints. Report strong and weak rises separately.
4. Settings that never learn are too few (4, all 31M or smaller) to be the only control.

## New dashboard
Written from scratch in `src/nnets_transformer/phases/`; it shares only the read-only `Repository` and its loading helpers with the RQ dashboard. One question per page, one fixed configuration, no menu of methods. `serve` runs in debug mode: it reloads itself and the open page when a file of the package changes, and shows errors in the page. Restart it only when the exports change.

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
- **29 December 2026, rule version 3:** trend-based start, stability-based end, no minimum rise; debug mode. Log `logs/phases-feasibility/20261229T112413-955587dbde/`.
- **29 December 2026, rule version 2:** significance-based start; feasibility repeated, dashboard and tests updated. Log `logs/phases-feasibility/20261229T111643-ca78a4c8e9/`.
- **29 December 2026:** branch, rule version 1, tests, feasibility check and first dashboard page. Results: `artifacts/phases-first-20261229/feasibility_rule1.csv` in the main checkout; log `logs/phases-feasibility/20261229T110614-3dfe9639aa/`.
- **Earlier evidence** (main checkout): `artifacts/trend-phases-20261229/README.md` and `artifacts/split-vs-whole-20261229/README.md`.
