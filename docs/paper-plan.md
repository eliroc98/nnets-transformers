# Paper plan

Agreed with the user on 29 December 2026: three new research questions, written in order (1, 2, 3), before the hub analysis. The research questions in the version of `main.tex` on `main` are **old**; anything there that is not listed below is superseded.

- **Paper:** branch `phases-first` of the paper repository, working copy `/Volumes/SandiskSSD/learning-dynamics/paper-phases`. `main` and the user's own copy in `paper/` are untouched. Not pushed.
- **Numbers and figures** come from `artifacts/phases-first-20261229/` in the main checkout; the scripts for the paper are in its `paper/` folder.

## RQ1. How can we identify training phases? (draft written)
- [x] Method: definition of a phase, score of a split, search, certainty of each cut, labels, how fits are assessed.
- [x] Results: one example (IOI 1B), choice of the fit, phases in all 50 settings, order of phases, robustness, shared timing.
- [x] Figures `phases_example.pdf`, `phases_all.pdf`; tables of fits and of robustness.
- [x] Choose the fit again with a cleaner experiment (user, 29 December): methods differ in one thing at a time, no obligation to keep the current one. `choose_fit/choose.py` in the artifacts folder.
  - What a phase is (level, free line, connected line) x noise (one for the curve, own per phase), plus RBF PELT; the current method and the first dashboard's PELT also exactly as they are; random cuts and one line as references.
  - Price of a cut: 5% of simulated curves with no change get a cut, with noise like that of real curves from half of the sizes; judged on the other half, then swapped.
  - Rule, fixed before the results: lowest mean surprise on hidden checkpoints (blocks of 3 and 12); within one standard error, the most stable cuts win.
  - If another method wins, show the user before changing any phase. Then rewrite the method, results and tables, and drop the caveat about revising the method after looking at the curves (expecting rises, falls and plateaus is common sense).
  - **Result (29 December):** the current method (connected lines, own noise) wins on both scores, so no phase changes. Mean surprise, P(correct) / task score: current 2.163 / 2.182; same with the 5% price 2.178 / 2.221; level with own noise 2.210 / 2.265; free lines with own noise 2.277 / 2.298; first dashboard's PELT 2.328 / 2.332; random cuts 2.634 / 2.622.
  - The current price (3 log n, the BIC price for three parameters per cut) was in use before this test, so it was not set on held-out sizes. Among methods whose price was, connected lines with own noise are still first: tied with level on P(correct) and more stable (0.78 against 0.74), just outside the tie on the task score (0.044 behind, standard error 0.041).
  - To report as limits: the lead over levels is small (95% interval includes 0 with the 5% price) and levels win on induction; on simulated curves free lines recover the shape better (error 0.4 against 1.0 noise units); without the noise level, connected lines with one noise predict the hidden scores best; the current price puts a false cut in 12% of flat simulated curves (5% price: 3.3 to 4.1 log n; same cuts in 44 of 50 settings).
  - Own noise per phase matters more than the shape: it wins for each of the three shapes on both scores.
  - One correction during the work: the first simulated no-change curves contained small jumps and gave prices that were too high. Fixed before the main comparison.
  - [x] Rewrite the method, results and tables of RQ1 with this comparison (accuracy removed, raw score now called task score).
- [ ] Scores: P(correct) and the task score. The task score is the one of Tigges et al. 2024 (logit difference for IOI and pronouns, probability difference for greater-than and SVA; checked in their paper) and our log-probability for induction. Do not call it logit margin. No accuracy (induction has none). For greater-than and SVA, P(correct) = (1 + score) / 2, so the phases are the same.
- [ ] Review by the user.

## RQ2. How can we represent the flow of influence, and how does it evolve? (draft written)
**Method**
- [x] Residual stream as the channel through which components communicate: shorten "The residual stream as a communication channel", "Virtual weights" and "Bandwidth" from `old_main.tex` (lines 255 to 268), citing Elhage et al. 2021.
- [x] How the networks are built: keep "Interventions and influence graphs" from the current text.
- [x] Size: why edges per node and comparison with random graphs.

**Results: experimental setup**
- [ ] Run the network measures on all the data of the first dashboard: 6 activation replacements (the 2 matched-donor ones do not exist for induction) and 21 thresholds. Comparing with random graphs took about 75 s for one configuration, and about 2 minutes for four others together.
  Done on 29 December for all replacements and thresholds: `run_networks.sh`, output in `networks/`. Matched donors have usable networks at only 7 of 21 thresholds, the resampled donor at 19. In a first test, matched-donor noising left IOI almost without edges below threshold 0.95.
- [ ] Nothing is fixed in advance (user): the configuration shown in the text is chosen from a radar. Proposed axes for choosing, quality only: usable networks, stability at neighbouring thresholds, agreement with the other configurations. Differences between phases, tasks and sizes are shown but not used to choose, because they are the results.
  - **Radar computed (29 December):** `networks/radar.py` (shifts of every metric), `networks/choose.py` (axes and rule), `networks/draw.py` (figure), definitions fixed in `radar.py` before the results. A usable network connects at least half of the components and has under 90% of the possible edges; a usable configuration has at least 90% of those in every task.
  - 27 of 126 configurations are usable: zero replacement .05 to .95, global mean .70 to .95, position mean and resampled donor only .95, matched donors none.
  - Zero replacement at .85 is best overall (0.85, then .90 with 0.84), with phases from either score. Added after the first look, because it is fairer to the global mean: agreement at the same threshold only. Same winner (zero .85 and .90 at 0.86); global mean .85 is next after zero .80 with P(correct), and third with the task score. The configuration used so far, global mean .90, has 0.77 there.
  - [x] Confirmed by the user (29 December): zero replacement at .85 is the main configuration; global mean .85, position mean .95 and resampled donor .95 are analysed separately. Results in `configurations/<name>/`, comparison in `configurations/compare.txt`; menu "network" on the three graph tabs. The results of global mean .9 stay in the root of the artifacts folder.
    - **Hold in all four:** start, fast rise and later phases have different graphs, while slow rise, plateau and fall cannot be told apart; the phases of another task separate them equally well; the graph is ahead of the score at the first fast-rise checkpoint (median 40 to 56% of its way, score 1%; 41 to 45 of 46 settings).
    - **Does not hold in all: "size matters most".** True with zero and global mean. With position mean and resampled donor the task counts about as much over all metrics from the fast rise on, and clearly more for topology (slow rise: task .52 and .49, size .28 and .27; unit: distance between two random phases). It is the replacement, not the threshold: zero and global mean at .95 still show size first (`configurations/same_threshold.txt`; 5 random graphs instead of 10).
    - **Clear changes shared by at least half of the settings:** 20 step and metric pairs in at least one of the four, none in all four, none reversed. The number of tested settings per step is 45, 29, 24 and 14. More edges per node after the fast rise is common only with zero and global mean.
    - **Following the learning of the own task:** no metric with zero, position mean and resampled donor; three with global mean .85 (closeness-out and out-strength medians, queries among in-strength hubs).
    - **Why the replacement matters (step 1, existing data only; `replacement_check/`):** prompts. Variation = how often two prompts of the same length have different tokens at the same position (induction .94, IOI .67, SVA .66, pronouns .36, greater-than .31; pronoun and SVA prompts are the released ones, the others drawn again from the generators). Position mean: distances between tasks follow the difference in variation (from step 4,000 r .96, p .008; untrained model r .78, p .025) and edges per node follow variation in 10 of 10 sizes. Resampled donor: only partly (edges p .042, distances r .30, p .18). Zero and global mean: no relation. No single task carries the effect. So statements about tasks rest on zero and global mean; comparisons between phases or sizes of the same task are valid for all, because the prompts are the same.
    - No new model runs for this (user: another method is not affordable).
    - **Standing in the literature:** matched prompts are recommended most (Zhang and Nanda 2024) but give at most 15% usable networks here and do not exist for induction. Then mean and resampled activations (Wang et al. 2023; Miller et al. 2024). Zero is common but criticised as arbitrary and out of distribution. That advice is about finding circuits, not about comparing networks between tasks.
    - [ ] Decision for the user: keep zero .85 as the main configuration (radar) or move to global mean .85 (second on the radar, better accepted, not tied to the prompts' wording).
    - **Graph before score, with AR(1) removed (asked by the user; `configurations/lead_ar1.py`):** levels correlate .81 to .85, residuals at most .14 to .16, with the graph two checkpoints ahead; the same with the score of another task of the model (.13 to .17). From step 1,000 all lags are between .02 and .08, no direction. So the lead is one early, shared reorganisation, not a checkpoint-by-checkpoint relation with the task.
    - To state in the paper: zero replacement can push the model into states it never reaches normally.
  - Averaging fails the rule: 3 of 61 common changes reverse with P(correct), 7 of 70 with the task score. Clearest: from slow rise to plateau, edges increase in 11 usable configurations and decrease with zero replacement at .25 and .30. So: separate analyses. At .95 the replacements agree only partly on how metrics shift (correlation .39 to .59 over all metrics; .23 to .62 for topology).
  - The two scores never give opposite common changes (333 compared, 181 common with both; correlation of median shifts .96).
  - Metrics relative to random networks use 5 random networks here and 10 in the dashboard; shifts correlate .997, all other metrics are identical.
- [x] Averaging is all or nothing (user): average over configurations only if no common change reverses direction between usable ones; otherwise separate analyses. No partial averages.
- [ ] The comparison across experimental settings is reported in both cases.

## RQ3. How do networks differ between phases?
- [ ] Method: table of metrics (move and update the current one), hub turnover and hub composition, Wasserstein distance between distributions, difference inside and between phases, the control with another task's phases, named changes and their test.
- [ ] Results: the other dashboard pages. The path of checkpoints; difference within and across phases; which metrics drive it; what usually changes at each step; sizes and tasks; the test that no metric follows its own task.
- [ ] Then the hub analysis (step 4 of [phases-first-plan.md](phases-first-plan.md)).

## At the end
- [ ] Abstract, introduction, discussion, limitations and title, once the three parts are fixed.
- [ ] Remove the superseded regressions, lag analysis, PELT with HMM and their tables.

## Log
- **29 December 2026, evening:** user's answers on the fit, the scores, the configuration and averaging added above. Paper text has no length limit.
- **29 December 2026:** plan and draft of RQ1. The method was revised after looking at the curves, and the text says so. References added after checking them on Crossref: Killick 2012, Truong 2020, Muggeo 2003, Schwarz 1978.
