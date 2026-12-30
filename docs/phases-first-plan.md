# Phases-first plan

Branch `phases-first`, from `expand` at `4ca304d`. **Status, 29 December 2026: steps 1 to 4 done.** Keep this file updated: tick a step when it is finished and add its result below.

## Question
Can the graph topology and hub metrics describe training? A clear "no" is also a finding.

## Why phases first
Regressions of the score on graph metrics explain almost nothing on held-out checkpoints, with or without phases. They only ask whether metrics follow each checkpoint-to-checkpoint change. A metric could still differ before, during and after a task is learned. So: find the phases from performance alone, then describe the graph in each. No time-series fit is needed inside a phase.

## Fixed choices
- **Configuration:** `mean/noising/global-valid-position-mean-v1`, threshold 0.9, P(correct); 5 tasks and 10 Pythia sizes. The six degraded 12B checkpoints stay out.
- **Phases use the score only,** never a graph metric; otherwise metrics would differ between phases by construction.
- **Phases** (`src/nnets_transformer/phases/rule.py`, now version 8; see its section below, which replaces the details listed here). No fixed number, order, direction or names, as the user asked on 29 December 2026:
  - A phase is a stretch where the score changes at a steady rate. Connected straight lines are fitted to the whole curve, over checkpoints; a cut is a bend.
  - Any number of bends up to 12 is tried. Each must improve the fit by 15 (twice the log-likelihood ratio, reduced for similar neighbouring checkpoints).
  - Brief dips are ignored, and a phase lasts at least 3 checkpoints.
  - **Support:** how often a cut returns, within 2 checkpoints, in 40 refits on a random 90% of the checkpoints. At least 80% counts as well supported.
- **Treatment of cuts** (agreed 29 December 2026):
  - **Firm** (returns in at least 80% of refits): used as it is.
  - **Moving** (a bend is there in at least 80%, but not always in the same place): becomes a transition zone, from the 5th to the 95th percentile of where it lands. Its checkpoints are left out. Overlapping zones are joined.
  - **Doubtful** (anything else): the two phases are merged. Very short phases, which the check cannot judge, are merged too and tested separately in step 5.
- **Descriptions come afterwards:** direction, gain and rate of each phase. **Learned** (the user's rule): the median score from the first rising phase on, and the final score, are above the checkpoints up to step 256 (1% level). **Strong:** that median rises by at least 0.1.

## Steps
- [x] **1. Feasibility:** checkpoints per phase in the 50 settings.
- [x] **1b. Robustness of the phases,** before any graph metric is used. Asked for by the user on 29 December 2026; moved forward from step 5.
- [x] **2. Fix the test in advance:** seven metrics, task-swap null and controls. Agreed on 29 December 2026.
- [x] **3. Describe the phases:** distribution of all 64 metrics in every phase, compared between phases, sizes and tasks; plus the test of task-specific links.
- [x] **3b. Similarity of graphs within and across phases.** Asked for by the user on 29 December 2026, before the hub analysis.
- [x] **4. Hubs:** turnover, composition by component type, and which components stay hubs (results at the end).
- [ ] **5. Robustness of the graph results:** very short phases, then other thresholds, replacements and scores.
- [ ] **6. Paper** (moved before step 4 by the user, 29 December 2026; see [paper-plan.md](paper-plan.md)): rewrite the research questions and report held-out R² beside adjusted R². `paper/main.tex` also still describes the old RBF penalty and log offset.

**A metric describes training** if its change is consistent across settings and beats both the null and the controls.

## Step 3b addition: similarity for every aggregation
- **Similarity** = 1 − Wasserstein distance / mean distance between two phases picked at random from all settings. 1 is identical, 0 no more alike than two random phases, below 0 less alike. "Difference between phases" (first called "similarity lost") is the extra distance between two kinds compared with graphs of the same kind, on the same scale; 0 means they cannot be told apart. **The page shows the opposite of similarity:** difference = 1 − similarity, so 0 is identical, 1 is as different as two random phases, and darker always means more different, in sections 2 and 3.
- **What is compared:** no aggregation, the phases of one setting (diagonal: first against second half of the phase, empty below 4 checkpoints); all sizes, pairs of sizes with the same task; all tasks, pairs of tasks with the same size; both, any two settings. The control gives each task the phases of another task of the same model.
- **Medians over the selections, all metrics:**

| | Start | Fast rise | Slow rise | Plateau | Fall | Slow rise with plateau | Start with later kinds |
|---|---|---|---|---|---|---|---|
| All tasks, one size | .65 | .33 | .58 | .63 | .20 | .58 | −.28 to −.10 |
| All sizes, one task | .38 | .17 | .39 | .34 | .17 | .34 | −.37 to −.20 |
| Both | .37 | .13 | .34 | .34 | .12 | .33 | −.34 to −.17 |

- **How phases follow each other** (50 settings): start to fast rise 45, fast to slow rise 29, slow rise to plateau 24, fast rise to plateau 14; every other step between two kinds at most 7. The most common full path is start, fast rise, slow rise, plateau (11 settings). The plot of single metrics follows this order, with rare steps and jumps last. Its 15 metrics are chosen from the usual steps only, because jumps such as start to plateau, which never happen directly, would otherwise decide the choice. It shows difference on both sides, so that darker always means more different.
- **What usually changes at each step** (section 4 of the similarity page): the named changes counted over the selected settings, per step from one phase to the next, for level, fluctuation and drift. Section 3 compares settings with each other and so hides small changes that most settings share; section 4 compares each setting with itself. Slow rise to plateau: edges per node rise in 22 of 24 cases, although section 3 shows a difference of only 0.03. Cases too short to be tested are not counted.
- **Named changes** (`changes.py`, `graph_changes.parquet`; page "The graph in each phase"): per setting and transition, every metric whose level shifted, whose fluctuation around its trend grew or shrank, or that began to drift, each with a plain name (densifies / thins out, more relayed / more direct, easier / harder to reach, reaches further / less, evens out / concentrates, reshuffles / settles, takes over / steps back; steadier / more unstable).
  - *Clear* = false discovery rate 5% per setting, with neighbouring checkpoints counted as related, and large (Cliff's delta .474, fluctuation 1.5 times, drift 2 fluctuations). Fluctuation needs 5 checkpoints in both phases, drift 8.
  - *Check on made-up metrics with the real phase lengths* (`step3b/changes_check.txt`): when nothing changes, at most 0.5% is named for the level (1.2% if the fast rise is 3 times noisier) and at most 3.6% for fluctuation. A shift of 3 fluctuations is found in 78% of cases, 63% beside a phase under 5 checkpoints.
  - Noise is measured around the trend of a phase. A first version counted a steady climb inside a phase as noise and missed clear shifts, such as edges per node in induction 1B.
  - *Most common names:* start to fast rise (45 transitions): values step back among betweenness hubs (27), rotary keys and queries among PageRank hubs (22, 21), out-strength evens out (21). Fast to slow rise (29): in-strength concentrates (16), more relayed (15), densifies (14), betweenness hubs settle (12). Slow rise to plateau (24): densifies (22), MLPs step back among in-strength hubs (16).
  - So slow rise and plateau look the same when settings are compared with each other, but inside a setting the graph keeps changing slowly (median 19 of 58 levels). Long phases also make small shifts clear. The names describe training in general.
- **Fixed:** in a single setting, one phase under 4 checkpoints used to empty the whole grid (27 of 50 settings). Now only its own cell, and the differences that need it, stay empty. Aggregated numbers were not affected.
- **Which metrics drive it** (`step3b/drivers.txt`; all sizes and tasks). The difference is an average over the 58 metrics, so it splits exactly by metric:
  - *Start to fast rise* (.42): 79% from hub composition. Rotary keys and queries leave the PageRank and in-strength hubs, values leave the betweenness hubs, MLPs enter the in-strength hubs; same direction in all 10 sizes.
  - *Fast rise to slow rise* (.16) *or plateau* (.20): about a third from hub turnover (6 of 58 metrics), which falls, and more edges per node.
  - *Slow rise to plateau* (.01): no metric above .06.
  - The control with another task's phases gives nearly the same values, so these changes follow training in general.
- **Odd checkpoint:** 1B at step 116,000 has fewer edges per node than its neighbours in four of five tasks (for example 9.2 to 7.3 in greater-than), which makes the average path jump there. Kept in; cause not checked. 12B at 58,000 is the largest shared jump of all (`step3b/odd_checkpoints.txt`).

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
- **After the treatment:** 102 firm cuts, 25 zones (from 27 moving cuts) and 18 merged; 177 phases, 2 to 5 per setting, each at least 3 checkpoints long.
- **Choices of the method:** the 102 well-supported cuts are found again in 98 to 102 cases when the evidence level, the shortest phase or the dip filter changes, and in 96 when training after step 100,000 is left out. The number of phases does change, in 8 to 19 of the 50 settings.
- **The time axis matters:** fitted over training steps instead of checkpoints, 78 of the 102 return. On that axis everything before step 1,000 is nearly one point, so the earliest cuts disappear or move.
- **Simulated curves** (0 to 4 bends, 50 per case): the number is right in 90% to 97% of cases and a cut is invented in 1% to 7%. It is worse, 80% and 15%, when noise is three times larger early in training. In noisy curves about 20% of the bends are missed.
- **Smooth bends** are approximated by a few lines, so a cut there is a summary, not an event.

## Step 1b result: do the phases hold?
Share of the 127 cuts (102 firm, 25 zones) found again within 3 checkpoints:

| Check | Found again |
|---|---|
| Evidence, shortest phase or dip filter changed | 95% to 99% |
| Other random refits; refits on 80% of the checkpoints | 99%; 94% |
| Time in steps instead of checkpoints | 91% |
| Training stopped at step 100,000 | 90% |
| Every other checkpoint from step 1,000 | 82% |
| Noise resampled around the fitted curve, 20 times | 94% |
| Margin instead of P(correct) | 91% |
| Accuracy instead of P(correct), 4 tasks (undefined for induction) | 79% |

- **Solid cuts:** 110 of 127 are found in at least 80% of both the method variants and the noise draws. By group: 84 of 88 firm cuts up to step 8,000, 9 of 14 later firm cuts, 17 of 25 zones.
- **Accuracy** finds the early cuts (96% of firm ones) but only about 40% of the later ones: late changes are often in confidence, not in the number of correct answers.
- **Not independent evidence for early cuts:** the cuts of another task of the same model fall within 3 checkpoints of an early firm cut 87% of the time, since all tasks learn then. For later firm cuts it is 16%, for later zones 23%.
- **Threshold and replacement** cannot change the phases: the score comes from the model without any intervention. It is the same under all six replacements (differences up to 0.0015 in one, with the same cuts).
- Files: `artifacts/phases-first-20261229/robustness/` in the main checkout; `cuts.csv` lists every cut.
- **Use (changed by the user, 29 December 2026):** all 127 cuts, 177 phases, with the 17 less robust ones marked. Merging those 17 hid real phases in 12 settings, 8 of them in 14M, 31M and 70M: 14M gendered pronoun became one flat phase explaining 0% of its curve, against 70% with its cuts. The test with 110 solid cuts and the main rise comparison below were made before this change.

Earlier versions, in `artifacts/phases-first-20261229/` (main checkout): 1 (10% to 90% of the gain), 2 (fixed minimum rise, end at 90%), 3 (trend test for the start, stability test for the end), 4 (steep, slow, late in a fixed order). All imposed a recipe; 3 also called slow, noisy rises finished too early.

## Step 2: the test, fixed before looking at any result (agreed)
**Why controls.** Almost everything in a network changes early in training. A metric that differs between two phases may only show that the model is less untrained. The control is the same model's other tasks: same weights, same checkpoints, but a different graph and a different moment of learning.

**How well tasks separate in time** (scores only). Until step 8,000, only 11 of 90 firm or moving cuts are more than 10 checkpoints from every cut of some other task. After 8,000 it is 32 of 39. So early phases, where most learning happens, are weakly controlled, and later ones well.

**The test** (`src/nnets_transformer/phases/controls.py`):
1. For every phase, take the change of the task's score and of the metric in its graph, each minus the average change of the other four tasks over the same checkpoints. General training cancels out.
2. Correlate the two (ranks) over all 177 phases.
3. Null: give each score the graph of another task, the same swap in all ten models, since they repeat the same five tasks. All 120 swaps are used, so p cannot be below 0.008. Correct over the metrics.
4. Report phases starting before and after step 8,000 separately as well.

**Metrics**, one from each group of near-duplicates (chosen from their correlations over checkpoints, without scores or phases): active nodes; number of edges (stands for density, mean strength, mean closeness-in); mean betweenness; PageRank unevenness (mean minus median); median in-strength; closeness-in unevenness; hub turnover (average over the six centralities). Hub composition and identity belong to step 4.

**Check on made-up metrics** with the real scores and phases, 240 metrics per case (`step2_design/`):

| Made-up metric | Found, all phases | Early | Later |
|---|---|---|---|
| follows training in general, or the average of all tasks | 5% | 5% | 7% to 8% |
| drifts in its own way in each task, unrelated to the score | 5% | 6% | 4% |
| own score is 10% of its variance (before adding a general trend) | 76% | 66% | 19% |
| own score is 25% | 99% | 98% | 37% |
| own score is 50% | 100% | 100% | 72% |

At the 5% level, not corrected over metrics. With the correction, false findings are at most 2%, and the 25% case is found in 82%. The later phases alone (41) can only show strong links, so a negative result there is weak evidence.

## Step 3 result: main test
Rank correlation between the task's own score change and its graph's change, both minus the other tasks; 110 solid cuts, 160 phases. p from all 120 task swaps; "corrected" is over the seven metrics.

| Metric | All phases | p | p corrected | Before 8,000 (132) | After 8,000 (28) |
|---|---|---|---|---|---|
| Active nodes | -0.12 | 0.44 | 0.86 | -0.18 | 0.18 |
| Number of edges | -0.19 | 0.07 | 0.45 | -0.33 (p 0.02, corrected 0.07) | 0.54 (p 0.008, corrected 0.02) |
| Mean betweenness | -0.09 | 0.52 | 0.97 | -0.08 | -0.17 |
| PageRank unevenness | 0.14 | 0.12 | 0.75 | 0.16 | 0.04 |
| Median in-strength | -0.06 | 0.53 | 1.00 | -0.10 | 0.16 |
| Closeness-in unevenness | -0.10 | 0.26 | 0.92 | -0.19 | 0.24 |
| Hub turnover | -0.06 | 0.60 | 1.00 | -0.08 | 0.25 |
| *Check: margin score* | 0.78 | 0.008 | | 0.82 | 0.55 |

- **No metric passes over all phases,** and the same holds with all 127 cuts. The check with a known answer is found, so the test works on these data.
- **Number of edges after step 8,000** passes the correction and does not depend on any single model. But it rests on 28 phases, and it is specific to threshold 0.9: 0.19 at 0.7, 0.39 at 0.8, 0.31 at 0.85, 0.02 at 0.95, none significant. With margin as the score it is 0.27 (p 0.08). Not robust, so not a finding.
- **Number of edges before step 8,000** goes the other way (-0.33). It is negative at 0.7 to 0.95 but significant only at 0.9, and absent in SVA and gendered pronoun. At most a hint.
- **What this does not say:** metrics may still change with training in general; the test removes that on purpose. A weak link (10% of a metric's variance) would be missed in about a quarter of cases before correction and more than half after it. After step 8,000 only strong links could be seen.
- The follow-up on edges was decided after seeing the result. Files: `artifacts/phases-first-20261229/step3/` in the main checkout.

### Repeated with every dashboard coefficient
Asked for by the user on 29 December 2026, after the seven-metric result: the dashboard's 68 coefficients without density and admissible density. Two of the 66 never change (median betweenness, mean PageRank), leaving **64: 12 topology, 6 hub turnover, 46 hub composition**. A component type that is never a hub in a setting counts as 0. Criteria fixed before running: corrected p at most 0.05 over all phases, and the same sign with p at most 0.05 at 3 or more of the thresholds 0.7, 0.8, 0.85, 0.95.

| | All phases (160) | Before 8,000 (132) | After 8,000 (28) |
|---|---|---|---|
| Metrics with p at most 0.05 (about 3 expected by chance) | 1 | 3 | 8 |
| Significant after correction | 0 | 0 | 1 |
| All 64 together, p | 0.25 | 0.22 | 0.05 |

- **No metric passes either criterion.** The largest correlation over all phases is 0.24 in size, the median 0.07.
- **All 64 together** do not match their own task better than another task's graph, also at 0.7, 0.8, 0.85 and 0.95 (p 0.09 to 0.69).
- **After step 8,000** there is a hint: 0.05 for the whole set (0.008 with all 127 cuts), and the share of rotary queries among in-strength hubs passes narrowly (0.62, corrected 0.05). The whole set does not reach 0.05 at any other threshold (0.08 to 0.38), and it is 28 phases, so it is not a finding.
- **Check on 64 made-up metrics** (40 runs): with 5 of them linked at 10%, 25% or 50% of their variance, each is found in 32%, 78% or 99% after correction, and the whole-set test finds the link in 90%, 100% and 100%. With none linked, the whole-set test gave 4 false alarms in 40.
- So even weak links spread over a few metrics would probably have shown up in the whole-set test. Files: `step3/all_metrics*`.

### Distributions in each phase, across sizes and tasks
**The point of the investigation** (user, 29 December 2026): how the graph changes in each phase, and whether sizes and tasks change alike. This is why all metrics are kept.

**Method** (`src/nnets_transformer/phases/graph.py`): level (median), overlap (-1 to 1, how often later values are higher) and spread around the trend (phases of at least 10 checkpoints). Phases with fewer than 5 checkpoints are not compared. Settings have 2 to 5 phases, so they are lined up on the phase in which the score rises most: the phase before it against the phase after it (36 settings), and the phase after it against the last one (17). The rise itself is often too short to describe.

- **Across the main rise the graph changes a lot, and alike:** 31 of 64 metrics move the same way in at least 80% of settings, 21 in at least 90%. More edges, higher strength and betweenness. Among hubs, MLPs gain; rotary queries and keys and the embedding lose.
- **Size matters more than task:** the changes of two settings correlate 0.86 with the same size, 0.74 with the same task, 0.72 with neither. Both beat shuffled labels (p 0.0005), but task adds almost nothing. After the rise: 0.59, 0.41 and 0.39 (task p 0.09).
- **Where sizes differ:** median in-strength and closeness-in fall in the three smallest models and mostly rise from 410M. In 6.9B and 12B, head outputs gain less, or lose, among betweenness and PageRank hubs.
- **After the main rise,** 10 metrics still move alike in at least 80% of settings: edges, mean strengths and closeness keep growing.
- **Are the cuts special for the graph?** Compared with the same windows moved slightly earlier and later: 0.52 for level and overlap (0.5 expected from drift). So no sign that the graph jumps at the cuts, but only 7 cuts, at steps 15,000 to 60,000, have room for this. The early ones, where most changes happen, cannot be checked. A first version with random places was dropped: it favoured early cuts.
- **Limits:** the phase before the main rise is mostly close to initialization, so its change also contains "trained against untrained". Hub turnover before step 1,000 is not comparable with later, because checkpoints are closer together.

### Step 3b result: how similar are graphs within a phase, and across phases? (29 December 2026)
Numbers before the correction for model size, see the next section. Mean Wasserstein distance over all 64 metrics between different tasks of the same size (size changes the graph most). Diagonal: same kind of phase.

| | Start | Fast rise | Slow rise | Plateau | Fall |
|---|---|---|---|---|---|
| Start | **0.30** | 0.89 | 1.06 | 1.09 | 1.11 |
| Fast rise | | **0.58** | 0.70 | 0.79 | 0.78 |
| Slow rise | | | **0.35** | 0.38 | 0.47 |
| Plateau | | | | **0.33** | 0.47 |
| Fall | | | | | **0.53** |

- **Extra distance** = distance between two kinds minus the mean of their diagonals; 0 means they cannot be told apart. Start against the rest: 0.45 to 0.77. Fast rise against later kinds: 0.22 to 0.33. Among slow rise, plateau and fall: 0.03 to 0.04 (only slow rise against plateau has an interval above 0: 0.01 to 0.06).
- **So the graph has three states: start, fast rise, afterwards.** After the fast rise it hardly depends on what the score does.
- **Fast rise graphs are the least alike** (0.58), mostly in hub turnover (0.89).
- **Not an effect of short phases:** 4 late checkpoints in a row are only 0.04 from whole late phases; the fast rise is 0.33 from them.
- **Control:** giving each task the phases of another task of the same model separates the graphs equally well (for example 0.34 instead of 0.33 for fast rise against plateau). The states follow the training of the model, not the learning of the particular task. The control is weak early on, because tasks of a model rise at nearly the same steps.
- **Map** (classical multidimensional scaling of all 188 settings x kinds; first four components, 71% of the variation):

| Component | Share | Explained by phase / size / task | Follows |
|---|---|---|---|
| 1 | 39% | 84% / 6% / 3% | training: start, fast rise, afterwards; strength rises, rotary keys and the embedding lose their share of the hubs |
| 2 | 19% | 10% / 87% / 0% | model size: active nodes, closeness |
| 3 | 8% | 61% / 6% / 2% | the fast rise: hub turnover |
| 4 | 4% | 2% / 21% / 2% | nothing clear |

- The phase, score, step, size and task are not features of the map. The phase only decides which checkpoints are pooled into a dot.
- **Single checkpoints** (principal component analysis of all 7,600, no phase used; asked for by the user): **a path, not separate groups.** Start checkpoints lie apart, fast-rise checkpoints spread along the way to the later ones, and slow rise, plateau and fall overlap. Components 1 to 4 show 21%, 16%, 7% and 5%; the phase explains 32%, 51%, 9% and 3% of them, size 58%, 38%, 42% and 47%, the task 1% to 6%. So the fast rise is a passage along a bent path, not a state of its own.
- **Size and task fixed** (asked for by the user; one analysis per setting, `step3b/fixed.py`): the path becomes sharp. Medians over 50 settings: component 1 holds 40% of the variation and the phase explains 91% of it. From start (0) to the last 20 checkpoints (1), fast rise sits at 0.51 (quartiles 0.40 to 0.62), slow rise 0.91, fall 0.93, plateau 0.98.
  - The phases of the other tasks of the same model explain component 1 equally well (91%; own phases better in 25 of 50), so this is still general training, not the task.
  - The direction is shared: 24 of 64 metrics have the same sign on component 1 in at least 98% of settings. Growing: number of edges, strength, closeness-out, mean betweenness, MLP among betweenness hubs, head outputs among in-strength and closeness-in hubs. rotary keys among closeness-out hubs. Shrinking: median PageRank, rotary keys among in-strength, PageRank and closeness-in hubs, keys among in-strength and closeness-in hubs, values among betweenness hubs, turnover of closeness-in, in-strength and betweenness hubs, the embedding among closeness-out and out-strength hubs.
  - After step 5,000 the graph keeps drifting slowly (rank correlation of the first component with the step: 0.94).
  - Gradual drift alone draws an arch on components 1 and 2, so the bend is not evidence of a turning point.
- The map with one dot per setting and kind of phase was removed from the page at the user's request (29 December 2026); its data are still written to `graph_map.parquet`.
- **Aggregated by size or by task** (the user chooses on the page; components computed again from the pooled checkpoints; medians):
  - All tasks together, one size (10 analyses): the phase explains 84% of component 1 (74 to 90%) and the task 3% (2 to 7%). The task shows more on component 2 (26%, range 7 to 47%), which holds 12% of the variation.
  - All sizes together, one task (5 analyses): size explains 58% of component 1 and the phase 40%; on component 2, 37% and 61%.
  - Phase, size and task overlap, so these shares are computed one factor at a time and need not add up to 100%.
- **The graph moves before the score** (exploratory): on the line from the first 5 to the last 20 checkpoints, the median setting has covered 40% at step 512 and 62% at step 1,000, when the score has covered 0% and 8%. At the first fast-rise checkpoint: graph 50% (47% without hub turnover), score 1%; the graph is ahead in 43 of 46 settings. To be checked: other scores (margin), thresholds, and whether this is specific to a task (the tasks of a model share it).
- Hub turnover at the start is not comparable with later: those checkpoints are much closer together.
- Code: `between.py`, `between_page.py`; checks in `step3b/`.

### Metrics compared with random graphs (user, 29 December 2026)
**The graph numbers in this section replace all others in this file.** Phases do not change: they use the score only.

- **What "depends on size" means:** random graphs on the real architecture with 6 to 36 layers (`size_check/null.py`). With a fixed share of possible edges, density, strength / maximum and betweenness / maximum are free of size; with fixed edges per node, edges per node and strength are. PageRank follows size in both unless multiplied by the number of nodes; closeness follows it in both. Real models resemble the second case: edges per node 3.0 (14M) and 3.6 (12B) at the start, share of possible edges 16% and 3%.
- **Correction** (`chance.py`, `graph.size_free`): every checkpoint is compared with 10 random graphs with the same nodes, number of edges and strengths, placed on the connections the architecture allows. Betweenness (mean), closeness-in and -out (mean, median), in- and out-strength (median) and PageRank (median) are divided by the mean of the random graphs; 1 is chance. Edges: per node. Active nodes: share of the possible ones.
- **Dropped:** mean strength (in and out are equal, and nearly the edges per node) and the embedding's share of the hubs (one per model). 58 metrics: 10 topology, 6 hub turnover, 42 hub composition.
- **Checked:** the fast routine reproduces the exported values (largest difference 2e-7, PageRank).

| Distance between different tasks | Same size | Over 50x, uncorrected | Over 50x, now |
|---|---|---|---|
| Topology, start | 0.15 | 1.22 | 0.91 |
| Topology, fast rise | 0.47 | 1.24 | 0.96 |
| Topology, slow rise | 0.40 | 1.64 | 1.36 |
| Topology, plateau | 0.38 | 1.72 | 1.37 |
| Topology, fall | 0.66 | 1.74 | 1.50 |

| All metrics | Same size | Same task | Neither | Task, adjusted |
|---|---|---|---|---|
| Start | 0.33 | 0.57 | 0.59 | -0.01 (p 0.004) |
| Fast rise | 0.63 | 0.73 | 0.81 | -0.04 (p 0.001) |
| Slow rise | 0.36 | 0.61 | 0.62 | -0.01 (p 0.001) |
| Plateau | 0.34 | 0.59 | 0.62 | -0.03 (p 0.001) |
| Fall | 0.58 | 0.78 | 0.81 | -0.02 (p 0.03) |

- **Size still matters for topology after the correction.** Larger models are further below chance: mean closeness-in / chance is 0.68 in 14M and 0.33 in 12B at the start, 0.56 and 0.28 after step 100,000. Size explains 84% of closeness-in and 90% of closeness-out (mean). Not because connections are local: they span as many layers as random ones, and random graphs with the same spans give the same trend (`size_check/span.py`). Cause not known.
- **All graphs are far from random:** betweenness is 0.01 of chance at the start and about 0.2 later; mean closeness about half.
- **All checkpoints together:** component 1 (20%) follows the phase (79%), hardly size (6%); component 2 (17%) follows size (86%). One task, all sizes (medians): phase 81% and size 8% of component 1. One size, all tasks: phase 88%, task 2%.
- **One setting at a time:** component 1 holds 38%, the phase explains 93% of it and the phases of other tasks 92%. The fast rise sits at 0.65 of the way.
- **Unchanged:** three states (extra distance: start against the rest 0.51 to 0.80, fast rise against later 0.20 to 0.30, later kinds 0.01 to 0.03); graph ahead of the score in 44 of 46 settings.
- **Task-swap test:** no metric passes at 0.7, 0.8, 0.9 and 0.95. At 0.85 three do over all phases: closeness-out (median), out-strength (median), queries among in-strength hubs. All metrics together: p 0.017 at 0.7 and 0.85, 0.08 to 0.35 elsewhere.
- **Tried and replaced the same day** (each saved in the artifacts): metrics per node (`per_node_metrics/`), which hid part of the size effect; share of possible edges and share of the largest node, never committed. Uncorrected results: `before_size_correction/`.

### Rule version 8: one score for the whole split (29 December 2026)
The user's definition: a good phase has **one steepness (with its direction) and one noise level**; add up the error over the phases and penalise the number of phases.

- **Score of a split:** sum over phases of 2 × checkpoints × log(noise of the phase), reduced for similar neighbouring checkpoints, plus 3 × log(number of checkpoints), about 15, per cut (position, steepness, noise). Lines stay connected. The split with the lowest score is searched directly.
- **Why a price is needed:** a search over 252 settings of version 7 for the lowest held-out error always chose the loosest one, with 6.0 cuts instead of 2.7 for about 6% less error.
- **Labels:** a phase is flat if its change is not significant, below 1.5 times its own fluctuation, or below 2% of the range. This replaces the limit of 10% of the range, which called clear slow rises plateaus (noticed by the user in 6.9B).
- **Refits** allow phases one checkpoint shorter, because a phase of three often loses one there. This keeps the flat start of 31M greater-than and changes 6 settings.

| 50 settings | Version 8 | Version 7 | PELT, line and noise per phase | PELT, RBF |
|---|---|---|---|---|
| True cuts found, 280 simulated curves | 99.7% | 80% | 98% | 78% |
| Simulated curves with a false cut | 2% | 5% | 4% | 57% |
| Held-out surprise (line and noise), gaps of 3 / 12 | 1.87 / 2.53 | 1.94 / 2.57 | 1.94 / 2.83 | 1.97 / 2.83 |
| Held-out error (line only), gaps of 3 / 12 | 1.41 / 2.14 | 1.33 / 2.12 | 1.37 / 2.36 | 1.46 / 2.39 |
| Long phases with uneven steepness / noise (5% by chance) | 19% / 12% | 27% / 35% | 22% / 18% | 20% / 22% |

- Version 8 is not better on plain held-out error: it spends cuts on changes of noise, which that error ignores. The simulated curves have straight phases, as the method assumes.
- **Phases:** 119 firm cuts, 45 zones, 9 dropped; 214 phases, 3 to 6 per setting; 46 settings learned, as before.
- **Robustness:** 140 of 164 cuts pass both checks: 89 of 91 firm cuts up to step 8,000, 24 of 28 later firm cuts, 27 of 45 zones. Late cuts depend on the density of checkpoints: with every other checkpoint 40% return. Margin finds 88% of all cuts, accuracy 67% (4 tasks; 31% of the later ones).
- **Checkpoints that measure the similarity of neighbours** (`TAIL`, 60): the number was never compared with others before. With the last 40 / 80, all 92 cuts up to step 8,000 and all 119 firm cuts are found, and 67 / 70 of the 72 later cuts (within 3 checkpoints of the cut or of its zone, as in the other checks); the same 46 settings have a fast rise. Command `window`; results in `robustness/tail_check/` (30 December 2026).
- **Decided by the user:** phases that differ only in noise stay separate.
- **Two phases of the same kind in a row** (19 cases, 14 of them plateaus) differ mostly in noise: in 13 of the 14 plateau pairs the second is steadier.
- **Direction:** 3 of 104 long phases still contain a turn that a separate test finds, all in induction plateaus (410M, and both of 2.8B); too weak to pay for a cut.

**Graph results with version 8**
- Same size / same task / neither (Wasserstein): Start .31/.58/.61, Fast rise .59/.73/.80, Slow rise .35/.63/.65, Plateau .34/.62/.65, Fall .54/.80/.83. Adjusted same-task effect: -.016, -.044, -.016, -.034 (all p .001), -.012 (p .04). Same conclusions with plateau limits of 0 to 2 times the fluctuation, except that the task effect in falls depends on the limit.
- From fast rise to slow rise or plateau, hub turnover (betweenness) falls in 93% to 100% of settings.
- Main test, all phases: no metric passes the correction at 0.7, 0.8, 0.9 or 0.95; at 0.85 one does (query share of the in-strength hubs) and the whole set has p .025. After step 8,000 the whole set has p .025 at 0.9 and is not significant elsewhere. A hint at most.
- Files: `splits/` (`evaluate.py`), `robustness/`, `step3/`; `run_all.sh` reruns everything. Version 7 results are in `rule7/`.

### Rule version 7: changes after inspecting all 50 plots (29 December 2026)
**These numbers replace the ones above wherever they differ.** Results of version 6 are in `artifacts/phases-first-20261229/rule6/`, the inspected plots in `eyeball/`.

- **Slowdowns after the fast rise were missed.** A steep rise that is not quite straight held most of the error (84% in 12B greater-than) and hid what followed. Now the steep phase stays where the first fit puts it, is judged by its own error, and the rest of the curve is searched again.
- **The fit stays within the observed scores.** It reached 1.05 in 1.4B gendered pronoun and made a false fall.
- **Flat** also means a change below 10% of the fitted range. With 0, 5 or 15% the conclusions are the same (`step3/plateau_limit.txt`).
- **Transition zones** are the shortest stretch with 80% of the refits (before: middle 90%). Two overlapping zones are separated when most refits have a bend for each. A phase has at least 3 checkpoints.
- **Dips** just before the fast rise are marked, not made phases (`dips.csv`): 12, at step 1,000 or 2,000 in IOI and greater-than; the one in 14M SVA is tiny.

**Phases:** 104 firm cuts, 29 zones, 21 merged; 183 phases, 3 to 5 per setting. 110 of the 133 cuts pass both robustness checks. 92% return under fresh noise.

**Are the cuts good? Held-out error** (`heldout/`): hide blocks of 3 checkpoints, find the cuts on the rest, predict the hidden ones. Mean absolute error over the local noise, capped at 10; 5 folds, 2 repeats.

| Method | Error | Version 7 is better in |
|---|---|---|
| Version 7 | 1.35 | |
| Version 6 | 1.37 | 25 of 50 settings |
| PELT, a line and a noise level per phase | 1.37 | 33 |
| PELT, RBF, a line per phase | 1.59 | 38 |
| PELT, RBF, a level per phase (first dashboard) | 1.71 | 44 |
| Random cuts, as many as version 7 | 2.91 | 50 |
| No cuts | 5.95 | 50 |

Difference to version 6: 0.020 (0.006 to 0.037); to PELT with lines: 0.022 (-0.029 to 0.077), so not distinguishable. Interpolating between the shown neighbours, without phases, gives 1.27. Per cut: 130 of the 133 used cuts improve the prediction, 15 of the 21 merged ones do, by much less.

**PELT comparison** (`pelt/`): exact PELT, one free line and one noise level per phase, penalty 25. Close to version 7 in simulations, but on the real curves it often turns the fast rise into a jump, so that phase disappears, and it returns fewer of its cuts in refits (58% against 68%). Kept as a cross-check.

**Graph results:** size matters in every kind of phase. Same task, adjusted for size, timing and checkpoints: start -0.012 (p .001), fast rise -0.041 (.001), slow rise -0.026 (.017), plateau -0.029 (.001), fall -0.022 (.047). The large task effect in the plateau (-0.099) came from few settings and is gone; the fast rise again has the largest. Hub turnover still falls and mean strength rises after the fast rise. No metric follows the learning of its own task over all phases at any threshold (whole set p .25 to .78).

### Rule version 6: every checkpoint is judged against the noise around it (29 December 2026)
**These numbers replace the ones above wherever they differ.** Results of version 5 are kept in `artifacts/phases-first-20261229/rule5/`.

**Why:** version 5 assumed equal noise along the curve, but late noise is about 40 times the early noise in the typical setting. Clear early changes were hidden: 14M greater-than, visibly flat, falling, then flat, had no cut before step 25,000.

**What changed:** checkpoints are weighted by local noise (21 checkpoints; a stretch counts as at most 3 times quieter than usual, so tiny drifts are not phases), and a cut needs evidence 18 instead of 15. On simulated curves (5 shapes, 4 kinds of noise) it finds 91% of the cuts instead of 87% and adds too many in 5% of curves instead of 14%. It is worse only for modest changes under equal noise (75% against 94% for flat, fall, flat).

**Phases:** 103 firm cuts, 18 transition zones, 18 doubtful cuts merged: 171 phases, 3 or 4 in every setting. 111 of 121 cuts pass every robustness check (110 of 127 before); early firm cuts 94 of 96, zones 13 of 18. All 50 settings have a separate start, ending by step 3,000. 46 settings are learned; 14M and 31M IOI and greater-than are not kept.

**Kinds** (`graph.kinds`, from the score only): *start* (the beginning, while the score has changed by at most 25% of its range; the largest is 18%), *fast rise*, *slow rise*, *plateau*, *fall*. Fast means more than 3.3% of the fitted score range per checkpoint, the middle of a wide gap (1.9% to 5.7%). 46 settings have a fast rise; in 3 of them it has two parts. Phases of the same kind in one setting are pooled. All cuts are used and the 10 less robust ones are dashed (user, 29 December 2026).

**Similarity:** the 5%, 25%, 50%, 75% and 95% quantiles of the 64 metrics, each centred and scaled over all rows, then rank correlation between two settings.

| Kind | Settings | Same size | Same task | Neither |
|---|---|---|---|---|
| Start | 50 | 0.80 | 0.53 | 0.50 |
| Fast rise | 46 | 0.44 | 0.28 | 0.14 |
| Slow rise | 31 | 0.76 | 0.39 | 0.36 |
| Plateau | 19 | 0.76 | 0.47 (p 0.05) | 0.36 |
| Fall | 18 | 0.57 | 0.30 (p 0.08) | 0.21 |

- **Size** counts in every kind (p < 0.001), most of all for topology (0.77 to 0.92).
- **Task** counts most clearly in the fast rise. Adjusted for size and for when the rise happens it is still +0.09 (p 0.001); among different sizes rising at nearly the same steps, 0.39 with the same task against 0.24. With at least 5 checkpoints (12 settings): 0.38 against 0.22, p 0.02. Still a lead: found by looking, and 38 of the 49 fast rises have 3 or 4 checkpoints. Plateau and fall show a similar difference (0.11 and 0.09) with few settings.
- **After the start, slow rise, plateau and fall are alike to each other** (0.28 to 0.40) and opposite to the start.

**Task-swap test, 64 metrics, all cuts** (`step3/all_cuts_late.txt`): over all phases no metric passes at any threshold (whole set p 0.18 to 0.68). After step 8,000 only 25 phases are left and the hint is weaker: whole set p 0.03 at 0.9, 0.06 at 0.85, 0.18 to 0.69 elsewhere; number of edges no longer passes the correction. One metric (median closeness-in) passes, at threshold 0.7 only.

### Wasserstein distance instead of correlated quantiles (user, 29 December 2026)
**This replaces the similarity table above.** A correlation of quantiles only says whether the same metrics are high and low; a distance says how far apart the distributions are. Unit: one standard deviation of the metric over all settings and kinds of phase, averaged over the 64 metrics. Lower is more alike; two phases picked at random are 0.89 apart. KS was not used: with 3 checkpoints each, two samples of the same distribution already score 0.58.

| Kind | Settings | Same size | Same task | Neither | Task, adjusted |
|---|---|---|---|---|---|
| Start | 50 | 0.29 | 0.56 | 0.59 | -0.01 (p 0.004) |
| Fast rise | 46 | 0.57 | 0.70 | 0.78 | -0.04 (p 0.001) |
| Slow rise | 31 | 0.33 | 0.62 | 0.64 | -0.01 (p 0.16) |
| Plateau | 19 | 0.33 | 0.60 | 0.70 | -0.10 (p 0.003) |
| Fall | 18 | 0.50 | 0.72 | 0.79 | -0.02 (p 0.11) |

"Adjusted" is the same-task effect after accounting for size, for when the phases start and end, and for how many checkpoints they have (`step3/wasserstein.py`).

- **Size** still counts most, in every kind of phase (p < 0.001).
- **Task** counts in the fast rise and in the plateau, not only while the task is learned. This softens the earlier claim. The plateau has only 19 settings.
- **From one phase to the next**, distributions move most into the fast rise (0.84 on average) and about 0.7 after it. Into the fast rise, hub composition moves most: rotary keys and queries and values lose share, MLPs gain. After it, turnover of hubs falls in almost every setting and mean strength rises in all.
- **Distance against size gap** (`graph_gaps.parquet`; 95% intervals from resampling settings): topology depends on size by far the most (start: 0.13 at the same size, 1.21 when one model is over 50 times larger). Hub turnover hardly depends on size. The task effect is largest between similar sizes (under 3 times: 0.55 against 0.67 in the fast rise, 0.31 against 0.52 in the plateau, the latter from 4 same-task pairs) and is gone or nearly so over 50 times.
- **Not yet compared with drift:** consecutive phases of any slowly changing metric differ, and most cuts are too early to test this.

## New dashboard
Written from scratch in `src/nnets_transformer/phases/`; it shares only the read-only `Repository` and its loading helpers with the RQ dashboard. One question per page, one fixed configuration, no menu of methods. `serve` runs in debug mode: it reloads itself and the open page when a file of the package changes, and shows errors in the page. Restart it only when the exports change.

- [x] **Which phases does each score curve have?** Phases of every model, the fitted lines and the support of each cut.
- [x] **How are the phases found, and can we trust them?** The score against the number of cuts for one setting, every check of every cut, the robustness over all settings, and the comparison with other methods (asked for by the user).
- [x] **Which cuts are uncertain?** Each weaker cut, the fit with and without it, and its position in every refit (from `cuts.json`).
- [x] **What does the graph look like in each phase?** For one size: a column per task, the score with its phases on top, then a list of what clearly changes at every transition, then a ridge plot of every metric in every phase, by category, with the same names beside it.
- [x] **How similar are graphs within a phase, and across phases?** Every single checkpoint on every pair of the first four components, with the path through training (the user chooses: no aggregation, all sizes together, all tasks together, or both; the path has the colour of the phase most checkpoints behind each point are in), and kind × kind grids of similarity per metric category for the same choice, and the metrics that make phases alike or different (the ones that are alike only because they are flat, one value in more than half of the checkpoints, can be left out).
- [x] **Is the same phase alike across sizes and tasks?** One figure: Wasserstein distance against size gap, for the same and for different tasks, by kind of phase and metric category (it replaced the heatmaps, user, 29 December 2026).
- [x] **Do the same components stay hubs?** Tab "Hubs" (`hubs_page.py`).
- [ ] **Does it hold elsewhere?** After step 5.

## Commands
From this worktree. `MAIN` is the main checkout, which holds the exports, results and environment:

```bash
MAIN=../nnets-transformers; export PYTHONPATH=src
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases feasibility --exports $MAIN/exports/full --output $MAIN/artifacts/phases-first-20261229 --log-root $MAIN/logs
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases chance --exports $MAIN/exports/full --output $MAIN/artifacts/phases-first-20261229/graph_chance.parquet --log-root $MAIN/logs
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases graph --exports $MAIN/exports/full --output $MAIN/artifacts/phases-first-20261229 --log-root $MAIN/logs
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases window --exports $MAIN/exports/full --phases $MAIN/artifacts/phases-first-20261229 --output $MAIN/artifacts/phases-first-20261229/robustness/tail_check --log-root $MAIN/logs
$MAIN/.venv-dashboard/bin/python -m nnets_transformer.phases serve --exports $MAIN/exports/full --log-root $MAIN/logs   # http://127.0.0.1:8060
$MAIN/.venv-dashboard/bin/python -m unittest tests.test_phases tests.test_phase_controls tests.test_phase_graph tests.test_phase_window -v
```

## Log
- **30 December 2026, number of last checkpoints for the similarity of neighbours:** log `logs/phases-window/20261230T182316-ec5a2294df/` (a first run, `20261230T172501-efb10740eb`, measured zones from the cut instead of the zone).
- **29 December 2026, metrics compared with random graphs, graph results rerun.** Logs `logs/phases-chance/20261229T175914-4b8fb2b93b/`, `logs/phases-chance/20261229T180110-1d360aca0f/`, `logs/phases-graph/20261229T180110-997ad88a1b/`.
- **29 December 2026, metrics per node (replaced) and graph results rerun.** Log `logs/phases-graph/20261229T174546-5e70f80f0c/`.
- **29 December 2026, size gap figure instead of heatmaps:** log `logs/phases-graph/20261229T150751-bd665ca4b4/`.
- **29 December 2026, step 3b, checkpoint map.** Log `logs/phases-graph/20261229T172635-b330089a36/`.
- **29 December 2026, step 3b, names:** clear changes between phases, named. Log `logs/phases-graph/20261229T185010-84bf8af292/`. Annotated example: `explained/4_which_metrics.png`.
- **29 December 2026, step 3b, metrics:** similarity and difference per metric. Log `logs/phases-graph/20261229T183158-ae6f1f31de/`.
- **29 December 2026, step 3b, aggregation:** similarity instead of distance, for the same selections as the checkpoint map; path coloured by the majority phase. Log `logs/phases-graph/20261229T181443-4115c153eb/`.
- **29 December 2026, step 3b:** similarity within and across phases, new page. Log `logs/phases-graph/20261229T170721-e2cc5f10f8/`.
- **29 December 2026, rule version 8, page on the splits and full rerun.**
- **29 December 2026, rule version 7, held-out measure, PELT comparison and full rerun:** logs `logs/phases-feasibility/20261229T152033-370ee85759/` and `logs/phases-graph/20261229T152237-726e260ee5/`.
- **29 December 2026, Wasserstein distance on both graph pages:** log `logs/phases-graph/20261229T150233-cf14a2263b/`.
- **29 December 2026, rule version 6 and full rerun:** logs `logs/phases-feasibility/20261229T144933-c0cab1742c/` and `logs/phases-graph/20261229T144954-a4b1f90e15/`.
- **29 December 2026, all 127 cuts on the graph pages:** log in `logs/phases-graph/`, last run of the day.
- **29 December 2026, graph before score:** section 5 of the page "Similarity between phases" (`lead.py`): way from start to end of graph and score, and the step at which each is halfway. The graph is halfway first in 33 to 40 of 46 settings (4 to 12 ties), but within a model the order of the tasks does not carry over (rank correlation -.15 to .12): general early training, not task-specific. Numbers: `configurations/lead.txt`.
- **29 December 2026, four network configurations:** graph results for zero .85 (main), global mean .85, position mean .95, resampled donor .95, with a menu on the graph tabs. Earlier graph findings above are for global mean .9; which of them hold everywhere is in [paper-plan.md](paper-plan.md).
- **29 December 2026, phases matched by what the score does:** log `logs/phases-graph/20261229T143509-55a29c7d7e/`.
- **29 December 2026, ridge and similarity pages:** log `logs/phases-graph/20261229T142834-b610c71bbb/`.
- **29 December 2026, step 3 finished:** distributions per phase and their page. Log `logs/phases-graph/20261229T124631-fd72cad114/`.
- **29 December 2026, step 3 repeated** with all dashboard coefficients except the two densities.
- **29 December 2026, step 3:** main test on the real graphs, with a follow-up on the number of edges.
- **29 December 2026, step 1b:** robustness of the phases.
- **29 December 2026, treatment of cuts and step 2 design:** transition zones, merged cuts, control test. Log `logs/phases-feasibility/20261229T120627-5698779ce4/`.
- **29 December 2026, rule version 5:** the curve decides the number of phases; support for each cut; results in `settings.csv`, `phases.csv` and `cuts.json`; page of uncertain cuts. Log `logs/phases-feasibility/20261229T114631-79de0cbbdb/`.
- **29 December 2026, rule version 3:** trend-based start, stability-based end, no minimum rise; debug mode. Log `logs/phases-feasibility/20261229T112413-955587dbde/`.
- **29 December 2026, rule version 2:** significance-based start; feasibility repeated, dashboard and tests updated. Log `logs/phases-feasibility/20261229T111643-ca78a4c8e9/`.
- **29 December 2026:** branch, rule version 1, tests, feasibility check and first dashboard page. Results: `artifacts/phases-first-20261229/feasibility_rule1.csv` in the main checkout; log `logs/phases-feasibility/20261229T110614-3dfe9639aa/`.
- **Earlier evidence** (main checkout): `artifacts/trend-phases-20261229/README.md` and `artifacts/split-vs-whole-20261229/README.md`.

## Step 4: do the same components stay hubs? (29 December 2026)
Hubs: components down to the elbow of the ranked centrality. Code: `phases/hubs.py`, `phases/hubs_page.py`; scripts in `artifacts/phases-first-20261229/hubs/` (`run.py`, `matrices.py`, then `publish.py` for the dashboard; `table.py`, `position.py`).

Identity kept beyond the types of the hubs (1: as inside a phase, 0: only types stay), global mean .85, elbow:

| | sending (out-strength, closeness-out) | betweenness | receiving (in-strength, closeness-in, PageRank) |
|---|---|---|---|
| Start to fast rise | .57 | .15 | .06 |
| Fast to slow rise | .52 | .47 | .21 |
| Slow rise to plateau | .81 | .77 | .55 |

- **Step by step:** receiving hubs switch around the fast rise (overlap with the last 20 checkpoints .24 at step 0, .59 at 5,000); sending hubs change gradually (.29, .40, .61 at 20,000). Betweenness hubs are the least stable.
- **Not specific to the task:** another task's phases change these values by at most .03 (.05 in the other configurations).
- **Not only position:** if chance also keeps the third of the depth, sending .46/.41/.74, receiving .02/.12/.40. Hubs of random networks on the same architecture overlap little with the real ones (.10 to .21; IOI and SVA, up to 2.8B).
- **Same order of the groups** in all four configurations and with the 95th percentile, but fast to slow rise is higher for receiving hubs there (.46).
