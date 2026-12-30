# Handoff: does splitting into phases improve adjusted R²?

**Author:** session 2026-12-29.
**Status:** done, 29 December 2026. Results and method: `artifacts/split-vs-whole-20261229/README.md`.

## Result
Splitting raises in-sample adjusted R² (median 0.00 to 0.36 at thresholds 0.7 and 0.9), more than random cuts do. It does not improve held-out prediction (mean change −0.060, 95% interval −0.117 to −0.005), and the graph metrics gain about as much with random cuts. By the decision rule below: splitting improves the in-sample fit, but does not reveal a graph effect.

Two changes from the plan: phases down to 5 checkpoints are fitted (user request), and the headline charges effective degrees of freedom, because nonzero coefficients can outnumber the checkpoints of a short phase. Pythia-12B was rerun without its six degraded checkpoints. The rest of this document is the original plan.

## Question
For each setting (task, model, replacement, threshold) and score, compare:

- **Standard fit:** one AR(1) regression over all training checkpoints.
- **Split fit:** find the training phases first, then fit one AR(1) regression per phase.

Does the split fit have a higher adjusted R², and if so, is that because graph metrics explain the score better within phases?

The user wants this answered before any work on lagged effects.

## First rough answer (superseded by the result above)
Rough comparison of the saved elastic nets (all 21 thresholds, three scores, in-sample). It covers the 2,803 of 7,049 multi-phase settings in which every phase could be fitted.

| Median per setting | Standard | Split |
|---|---|---|
| R² | 0.054 | 0.126 |
| Selected coefficients | 2 | 12 |
| **Adjusted R²** | **0.017** | **0.009** |

- R² rises, but the extra coefficients account for the rise. Adjusted R² is higher with the split in only 29% of settings.
- The mean difference in adjusted R² (split minus standard) is −0.095, 95% interval −0.115 to −0.077, resampling task and model pairs. At thresholds 0.7–0.9 it is −0.106 (−0.152 to −0.067).
- Sanity check: in one-phase settings with the same checkpoints, the difference is 0.000, as it should be.

**Do not report these as the final answer.** The two adjusted R² values are not on the same scale:

1. **Different targets.** The standard R² is the share of variance left by one whole-run AR(1). The split R² is the share left by a separate mean and AR(1) in each phase. Whatever the phase means and AR(1)s explain is missing from the split R², which can make the split look worse than it is.
2. **Different checkpoints.** The two fits drop incomplete checkpoints differently, and phases under 20 checkpoints are not fitted.
3. **The cuts are not charged for.** They were chosen from the same data, including the scores. Adjusted R² only counts coefficients, which can make the split look better than it is.

Held-out results point the same way, but do not answer the question directly. Coefficients per phase beat coefficients shared by all phases by only +0.007 (95% interval −0.001 to 0.016; thresholds 0.7–0.9). Both sides of that comparison already use a separate AR(1) per phase, so it is not split against standard.

## Fair comparison to run
Fit four models on **exactly the same checkpoints** of each setting:

| Model | AR(1) and mean | Graph metrics |
|---|---|---|
| A0 | one for the whole run | none |
| A1 (standard) | one for the whole run | one set of coefficients |
| B0 | one per phase | none |
| B1 (split) | one per phase | one set per phase |

Express each model's residuals in score units and measure them against the same baseline, A0:

`adjusted R² = 1 − [RSS / (n − k)] / [RSS_A0 / (n − 2)]`

Here `n` is the number of predicted checkpoints and `k` counts every fitted parameter: means, AR(1)s and metric coefficients, over all phases.

- **B1 − A1** answers the user's question.
- **B0 − A0** is what splitting gains without any graph metric.
- **(B1 − B0) − (A1 − A0)** is what splitting adds to the graph metrics' contribution. A gain in B1 − A1 that comes only from B0 − A0 says nothing about graph metrics.

**Choices to keep fixed**
- **Row matching:** the first checkpoint of each phase has no within-phase predecessor, so drop it from all four models.
- **Phases under 20 checkpoints:** use A1's predictions there in B1, and A0's in B0. Every checkpoint stays in, and these phases neither help nor hurt the split.
- **Predictors:** the same candidate list on both sides, dropping only what is constant in the data being fitted.
- **Estimators:** run both the elastic net (`k` = nonzero coefficients, an approximation) and the dashboard's OLS (`standardized_ols`, `k` from its `rank`).
- **OLS needs a short list as well.** In 20% of the fitted phases there are at least as many candidate predictors as residual degrees of freedom, so OLS fits perfectly or adjusted R² is undefined. Repeat OLS with 9 fixed variables: `num_edges`, `active_nodes`, mean minus median of the six centralities, and mean hub churn.

**Controls**
- **Random cuts:** repeat B0 and B1 with the same number of random cuts and as many phases of at least 20 checkpoints; use at least 20 draws. This is what charges for choosing the cuts.
- **Cuts found without the scores** (`cuts_without_scores`): repeat B1 − A1 with these.
- **Held-out version:** score A0, A1, B0 and B1 on the same held-out blocks, refitting everything without the block. In-sample adjusted R² alone is not reliable with this many candidate metrics.

**Reporting**
- Headline: multi-phase settings at thresholds 0.7 and 0.9. Then all 21 thresholds, and each score separately.
- Give the median, the share of settings where the split is better, and intervals that resample (task, model) pairs. Replacements and thresholds of the same pair share one score series, so they are not independent.
- One-phase settings must give B1 = A1. Use them as a test of the code.

**Decision rule (proposed; confirm with the user)**
- *Splitting improves the fit* if B1 − A1 is above zero, and larger than with random cuts.
- *Phases reveal a graph effect* only if (B1 − B0) − (A1 − A0) also beats random cuts, and the held-out version agrees.

## Pitfalls
- **Do not compare with the dashboard's displayed adjusted R².** Its median is 0.52 for the margin at 0.7–0.9, against 0.03 for the whole-run elastic net. It uses OLS with more predictors, including overlapping ones, so the gap reflects the estimator, not the phases. Compare OLS with OLS.
- **Do not average adjusted R² over phases.** Short phases can give extreme values (the lowest is −15). Add up residuals over the setting first.
- **The start of training can dominate.** Scores change most there. Report the comparison again using only checkpoints from step 1,000.
- **Aggregated fits (sizes or tasks together) are a separate question.** Their gain comes from timing shared by all runs early in training (`results/control.txt` in the aggregated folder). Leave them out of the headline.
- **Pythia-12B: updated 29 December 2026.** Six of its checkpoints (35000, 36000, 44000, 49000, 51000, 59000) have degraded weights and must be left out (user decision; see `AGENTS.md`). `phases-20261228/inputs/` and all results listed below still include them: take the 28 12B inputs from `artifacts/pythia-12b-clean-20261229/inputs/` and rerun 12B before reporting 12B or all-model numbers.

## Files
Paths are relative to the repository root. `artifacts/` is git-ignored, so these exist only on this machine's external drive.

| Path under `artifacts/` | Content |
|---|---|
| `split-vs-whole-20261229/code/naive.py`, `results/naive.txt` | The rough comparison above |
| `phases-20261228/inputs/` | 280 pickles: `D[threshold] = {"X": metrics by step, "y": {score: values}}` |
| `elastic-net-20261228/code/en.py` | Elastic net, AR(1) prewhitening, held-out blocks; `spec()` builds the predictors |
| `elastic-net-20261228/results/fits.parquet` | Standard fits; use `method == "ar1"` |
| `phases-with-scores-20261228/results/phases_spacing.parquet` | Phases at 0.7, 0.8, 0.9: `lengths`, `cuts_without_scores` |
| `phase-regressions-aggregated-20261228/single/phases_other_thresholds.parquet` | Phases at the other 18 thresholds, same columns |
| `phase-regressions-20261228/code/phasereg.py` | Split fits; `prepare`, `segments`, `starts` and `randomcuts` are reusable |
| `phase-regressions-20261228/code/predictions.py` | Shows how to turn a phase fit back into score units |
| `phase-regressions-20261228/results/phase_fits.parquet` | Split fits at 0.7, 0.8, 0.9 (`r2_in` = in-sample, `r2` = held-out) |
| `phase-regressions-aggregated-20261228/single/results/phase_fits.parquet` | Split fits at the other 18 thresholds |
| `phase-regressions-aggregated-20261228/code/fast.py` | Faster call of the same solver, identical results |

The dashboard's OLS is `standardized_ols` in `src/nnets_transformer/analysis/timeseries.py`; `topology_hub_coefficients` in `src/nnets_transformer/dashboard/rq.py` applies it to every setting.

Rerun the rough comparison with:
```bash
.venv-dashboard/bin/python artifacts/split-vs-whole-20261229/code/naive.py
```

## State of the repository
- **Uncommitted work** on branch `expand` includes the user's own dashboard edits. Do not discard or commit anything without asking.
- **Write new results to `artifacts/split-vs-whole-20261229/`**, not to `cache/dashboard/` or `exports/`. The user wants the current dashboard results left as they are.
