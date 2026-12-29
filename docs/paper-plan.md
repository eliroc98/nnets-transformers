# Paper plan

Agreed with the user on 29 December 2026: three new research questions, written in order (1, 2, 3), before the hub analysis. The research questions in the version of `main.tex` on `main` are **old**; anything there that is not listed below is superseded.

- **Paper:** branch `phases-first` of the paper repository, working copy `/Volumes/SandiskSSD/learning-dynamics/paper-phases`. `main` and the user's own copy in `paper/` are untouched. Not pushed.
- **Numbers and figures** come from `artifacts/phases-first-20261229/` in the main checkout; the scripts for the paper are in its `paper/` folder.

## RQ1. How can we identify training phases? (draft written)
- [x] Method: definition of a phase, score of a split, search, certainty of each cut, labels, how fits are assessed.
- [x] Results: one example (IOI 1B), choice of the fit, phases in all 50 settings, order of phases, robustness, shared timing.
- [x] Figures `phases_example.pdf`, `phases_all.pdf`; tables of fits and of robustness.
- [ ] Review by the user.

## RQ2. How can we represent the flow of influence, and how does it evolve?
**Method**
- [ ] Residual stream as the channel through which components communicate: shorten "The residual stream as a communication channel", "Virtual weights" and "Bandwidth" from `old_main.tex` (lines 255 to 268), citing Elhage et al. 2021.
- [ ] How the networks are built: keep "Interventions and influence graphs" from the current text.
- [ ] Size: why edges per node and comparison with random graphs.

**Results: experimental setup**
- [ ] Run the network measures on all the data of the first dashboard: 6 activation replacements (the 2 matched-donor ones do not exist for induction) and 21 thresholds. Comparing with random graphs took about 75 s for one configuration, and about 2 minutes for four others together.
- [ ] Choose how to present it. Proposal: one fixed configuration in the text (global mean, threshold 0.9), and a radar that shows for every configuration how far the same statements hold. The old radar ranked configurations by adjusted R², which no longer fits the questions. Possible axes, all "outward is better":
  1. usable networks: share of settings and checkpoints with a network that is neither empty nor complete
  2. agreement with the fixed configuration on the direction of change at each step between phases
  3. difference between phases, compared with the difference inside a phase
  4. agreement between tasks
  5. agreement between sizes
  6. stability at the neighbouring thresholds
- [ ] Average over configurations only if they agree. Rule to fix before looking: for each named change, the share of usable configurations with the same direction. Average where they agree, and report the exceptions; otherwise keep the fixed configuration and show the disagreement.
- [ ] Do not choose the configuration by the result it gives; report that 0.9 and the global mean were fixed before this comparison.

## RQ3. How do networks differ between phases?
- [ ] Method: table of metrics (move and update the current one), hub turnover and hub composition, Wasserstein distance between distributions, difference inside and between phases, the control with another task's phases, named changes and their test.
- [ ] Results: the other dashboard pages. The path of checkpoints; difference within and across phases; which metrics drive it; what usually changes at each step; sizes and tasks; the test that no metric follows its own task.
- [ ] Then the hub analysis (step 4 of [phases-first-plan.md](phases-first-plan.md)).

## At the end
- [ ] Abstract, introduction, discussion, limitations and title, once the three parts are fixed.
- [ ] Remove the superseded regressions, lag analysis, PELT with HMM and their tables.

## Log
- **29 December 2026:** plan and draft of RQ1. The method was revised after looking at the curves, and the text says so. References added after checking them on Crossref: Killick 2012, Truong 2020, Muggeo 2003, Schwarz 1978.
