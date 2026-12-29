# Phases-first plan

Branch `phases-first`, from `expand` at `4ca304d`. **Status, 29 December 2026: step 1 done, with rule version 5; step 2 not started.** Keep this file updated: tick a step when it is finished and add its result below.

## Question
Can the graph topology and hub metrics describe training? A clear "no" is also a finding.

## Why phases first
Regressions of the score on graph metrics explain almost nothing on held-out checkpoints, with or without phases. They only ask whether metrics follow each checkpoint-to-checkpoint change. A metric could still differ before, during and after a task is learned. So: find the phases from performance alone, then describe the graph in each. No time-series fit is needed inside a phase.

## Fixed choices
- **Configuration:** `mean/noising/global-valid-position-mean-v1`, threshold 0.9, P(correct); 5 tasks and 10 Pythia sizes. The six degraded 12B checkpoints stay out.
- **Phases use the score only,** never a graph metric; otherwise metrics would differ between phases by construction.
- **Phases** (`src/nnets_transformer/phases/rule.py`, version 5). No fixed number, order, direction or names, as the user asked on 29 December 2026:
  - A phase is a stretch where the score changes at a steady rate. Connected straight lines are fitted to the whole curve, over checkpoints; a cut is a bend.
  - Any number of bends up to 12 is tried. Each must improve the fit by 15 (twice the log-likelihood ratio, reduced for similar neighbouring checkpoints).
  - Brief dips are ignored, and a phase lasts at least 3 checkpoints.
  - **Support:** how often a cut returns, within 2 checkpoints, in 40 refits on a random 90% of the checkpoints. At least 80% counts as well supported.
- **Descriptions come afterwards:** direction, gain and rate of each phase. **Learned** (the user's rule): the median score from the first rising phase on, and the final score, are above the checkpoints up to step 256 (1% level). **Strong:** that median rises by at least 0.1.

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
| Not kept | 3 (14M and 31M IOI, which fall below chance level; 31M greater-than) |
| No rise | 1 (14M greater-than) |

- **Number of phases:** 2 in 2 settings, 3 in 15, 4 in 21, 5 in 8, 6 in 4.
- **Support:** 102 of 147 cuts are well supported; 23 return in less than half of the refits. The early cuts are firm (median 100% for the first two), later ones less so (median 63%).
- **The 45 weaker cuts:** in 27, at least 80% of refits put a bend in the same stretch, so the change is there but its position is uncertain; most are gradual slowdowns. The other 18 may not exist. Several of these sit beside a phase of only 3 checkpoints (IOI 1B, 1.4B and 12B before step 1,000; 410M gendered pronoun at 8,000). Leaving out one checkpoint there makes the phase too short to be found, so their low support says little either way.
- **Choices of the method:** the 102 well-supported cuts are found again in 98 to 102 cases when the evidence level, the shortest phase or the dip filter changes, and in 96 when training after step 100,000 is left out. The number of phases does change, in 8 to 19 of the 50 settings.
- **The time axis matters:** fitted over training steps instead of checkpoints, 78 of the 102 return. On that axis everything before step 1,000 is nearly one point, so the earliest cuts disappear or move.
- **Simulated curves** (0 to 4 bends, 50 per case): the number is right in 90% to 97% of cases and a cut is invented in 1% to 7%. It is worse, 80% and 15%, when noise is three times larger early in training. In noisy curves about 20% of the bends are missed.
- **Smooth bends** are approximated by a few lines, so a cut there is a summary, not an event.

Earlier versions, in `artifacts/phases-first-20261229/` (main checkout): 1 (10% to 90% of the gain), 2 (fixed minimum rise, end at 90%), 3 (trend test for the start, stability test for the end), 4 (steep, slow, late in a fixed order). All imposed a recipe; 3 also called slow, noisy rises finished too early.

## Why controls, and proposed step 2 (not yet agreed)
Almost everything in a network changes early in training, so a metric that differs between an early and a late phase may only show that the model is no longer untrained. A control is a case where that general change happens but learning of the task does not.

1. **Main control, tasks of the same model.** All tasks share the same weights at every checkpoint, but each has its own graph and its own start. In 1B, induction starts to rise at step 512 and IOI at 1,000 to 2,000, reaching most of its gain by 5,000. In between, a metric that follows learning should already move in the induction graph and not yet in the IOI graph. One that follows training in general moves in both.
2. **Most useful pairs:** IOI against the other tasks. Most other starts are too close together to tell apart.
3. Compare consecutive phases across well-supported cuts, in the learned settings, where both have at least 5 checkpoints. Report strong and weak rises separately. To revisit now that the number of phases varies.
4. Settings that never learn are too few (4, all 31M or smaller) to be the only control.

## New dashboard
Written from scratch in `src/nnets_transformer/phases/`; it shares only the read-only `Repository` and its loading helpers with the RQ dashboard. One question per page, one fixed configuration, no menu of methods. `serve` runs in debug mode: it reloads itself and the open page when a file of the package changes, and shows errors in the page. Restart it only when the exports change.

- [x] **Which phases does each score curve have?** Phases of every model, the fitted lines and the support of each cut.
- [x] **Which cuts are uncertain?** Each weaker cut, the fit with and without it, and its position in every refit (from `cuts.json`).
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
- **29 December 2026, rule version 5:** the curve decides the number of phases; support for each cut; results in `settings.csv`, `phases.csv` and `cuts.json`; page of uncertain cuts. Log `logs/phases-feasibility/20261229T114631-79de0cbbdb/`.
- **29 December 2026, rule version 3:** trend-based start, stability-based end, no minimum rise; debug mode. Log `logs/phases-feasibility/20261229T112413-955587dbde/`.
- **29 December 2026, rule version 2:** significance-based start; feasibility repeated, dashboard and tests updated. Log `logs/phases-feasibility/20261229T111643-ca78a4c8e9/`.
- **29 December 2026:** branch, rule version 1, tests, feasibility check and first dashboard page. Results: `artifacts/phases-first-20261229/feasibility_rule1.csv` in the main checkout; log `logs/phases-feasibility/20261229T110614-3dfe9639aa/`.
- **Earlier evidence** (main checkout): `artifacts/trend-phases-20261229/README.md` and `artifacts/split-vs-whole-20261229/README.md`.
