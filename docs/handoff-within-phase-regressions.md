# Handoff: regressions within training phases

**Author:** session 2026-12-28.
**Status:** open, not started. Self-contained for a fresh session.

## Goal
Test whether graph metrics predict the behavioral score **within** a training phase, given that they barely do over the whole run (RQ1). The phase cuts already exist; no within-phase regression has been fitted.

**Pythia-12B is included without seven checkpoints** (user decision, 29 December 2026): `step50000`, which is incomplete, and steps 35000, 36000, 44000, 49000, 51000 and 59000, whose re-uploaded weights are degraded. All numbers below are without them. The exports and `artifacts/phases-20261228/inputs/` still contain the six, so take the 12B inputs from `artifacts/pythia-12b-clean-20261229/inputs/`.

**Update, 29 December:** a later session has fitted within-phase regressions (`artifacts/phase-regressions-20261228/`, `artifacts/phase-regressions-aggregated-20261228/`, `docs/handoff-split-vs-whole-adjusted-r2.md`). Read those before starting. Their 12B and all-model numbers still include the six degraded checkpoints.

## Where things stand

**1. Whole-run regressions predict almost nothing out of sample.**
One elastic net was fitted per (task, model, replacement, threshold, score), over all 21 thresholds. With AR(1) prewhitening and at least 100 checkpoints (7,396 fits):

| | Result |
|---|---|
| Median held-out R² | about 0 for margin, P(correct) and accuracy |
| Fits with held-out R² above 0.05 | 12% (13% at thresholds 0.7–0.9) |
| Fits selecting no predictor | 48% |
| Stable predictors per fit, margin | 2.4, against 1.1 with a time-shifted score |

The dashboard's in-sample adjusted R² (about 0.4 at 0.7 and 0.9) is therefore probably mostly overfitting.

**2. Most runs have one cut in their graph dynamics.**
At thresholds 0.7, 0.8 and 0.9, 407 of 605 usable fits (67%) have more than one phase, almost always two. The false-alarm rate was 3% on synthetic data. The score was not used to find the cuts, so using them in a regression on the score is not circular.

**3. There is no common cut.** Cuts agree between model sizes no more than chance, and only partly between thresholds of the same setting (29% within 10,000 steps, 19% by chance). Use each fit's own cut, not one global step. Graph cuts do not fall near score cuts more often than chance either.

## Why not simply refit the elastic net per phase
Phases are short. In the 393 two-phase fits, the median phase has 70 checkpoints and a quarter have 42 or fewer. Only 39% of these fits have at least 50 checkpoints in both phases. The whole-run elastic net used about 45 predictors, which is too many for that.

## Proposed next step
None of this has been agreed in detail; confirm the design with the user first.

1. **Use only the 9 phase variables:** `num_edges`, `active_nodes`, mean minus median of the six centralities, and average hub churn. Fix this list before looking at any score results.
2. **Use the two-phase fits** at 0.7, 0.8 and 0.9, with each fit's own `best_cut`. Require at least 30 checkpoints per phase (71% of them qualify) and report the 50-checkpoint subset too.
3. **Pool settings within "before cut" and "after cut".** Prewhiten and standardize inside each phase, fit ridge or elastic net, and hold out whole (task, model) settings. Per-fit models can be a secondary check.
4. **Compare held-out R² with three baselines:** the same 9 variables without a cut, the same model with cuts at random steps, and a time-shifted score.
5. **Then add lags.** Only same-checkpoint effects have been tested so far.

**Decision rule:** claim a phase effect only if real cuts beat both the no-cut and the random-cut baselines on held-out settings. Otherwise report that splitting by phase does not help.

## Pitfalls
- **Replacements are not independent.** All replacements of a (task, model) share one score series. Weight and resample by setting, not by fit.
- **Fit everything on training data only:** the AR(1) coefficient, scaling and penalties. `en.py` already does this within a run.
- **Start at step 1,000.** Earlier checkpoints are log-spaced, and the cuts were found on the evenly spaced part.
- **Do not judge by in-sample R² or by t-statistics after selection.**
- **Mean minus median** drops a centrality's overall level. For PageRank it is minus the median, because the mean never varies.

## Files
All paths are relative to the repository root. `artifacts/` is git-ignored, so these exist only on this machine.

| Path | Content |
|---|---|
| `artifacts/phases-20261228/inputs/` | 280 pickles (replace the 28 for 12B, see above), one per trajectory: `D[threshold] = {"X": predictors by step, "y": {score: values}}` |
| `artifacts/pythia-12b-clean-20261229/all-models/phases/results/phases.parquet` | One row per fit: `phases`, `best_cut`, `cuts`, p-values, cross-checks |
| `artifacts/phases-20261228/code/phases.py` | Cut detection; `variables()` builds the 9 variables |
| `artifacts/elastic-net-20261228/code/en.py` | Prewhitening, blocked cross-validation, elastic net, stability selection |
| `artifacts/pythia-12b-clean-20261229/all-models/elastic-net/results/` | Whole-run results (`fits.parquet`, `coefficients.parquet`, `summary.txt`) |

`best_cut` is filled in even when `phases` is 1, so filter on `phases == 2`.

To reproduce the cuts with the original inputs, which takes about a minute (use a new output folder, because finished parts are skipped):
```bash
.venv-dashboard/bin/python artifacts/phases-20261228/code/phases.py artifacts/phases-20261228/inputs artifacts/phases-new
.venv-dashboard/bin/python artifacts/phases-20261228/code/summary.py artifacts/phases-new   # create artifacts/phases-new/results first
```

## State of the repository
- **Uncommitted work** on branch `expand`: the phase-detection fixes (T12d), the dashboard speed fixes (T12e), and earlier dashboard edits by the user. Do not discard or commit any of it without asking.
- **The dashboard leaves out the six 12B checkpoints** and its saved fits were recomputed on 29 December 2026.
- **Keep new results out of `cache/dashboard/` and `exports/`.** The user wants the current dashboard results left as they are. `fitcache.save` keeps only three files and would delete saved fits.
- **Stored HMM regimes** in the exports are outdated and ignored, so the dashboard fits them live until `scripts/build_features.py` is rerun.
