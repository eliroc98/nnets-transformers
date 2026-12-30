# Paper plan

## Current manuscript and author review

This plan includes the paper polish handoff and supersedes the earlier drafting notes below. Start here, then read `/Volumes/SandiskSSD/learning-dynamics/paper/main.tex`. The current draft of *Component Influence Across Phases of Transformer Training* includes the title, abstract, introduction, related work, methods, results for all three questions, discussion, limitations and conclusion. See [the phases-first plan](phases-first-plan.md) for methods, saved results and commands. Record new decisions and completed revisions here.

**Order of explanation (30 December 2026).** Introduce the study in terms of **component influence networks**. Reserve the first mention of *circuits* in the manuscript prose for the passage that explains how they differ from influence graphs. After that passage, use the term where relevant, including when discussing prior work. We do not extract circuits in this study. Preserve published titles in the bibliography.

Open with a declarative statement about what final performance leaves unresolved. Draw on Biderman et al. (2026, §§2.1–2.4 and 3.1) to explain why it matters to study the order of changes across checkpoints and the effects of varying training conditions across runs. Prediction, intervention during training and the design of training procedures are goals of their broader research programme. Our study describes changes across saved checkpoints. Tigges et al. (2024) illustrate how a strategy can persist while its implementation changes. We track the distribution of influence and the identities of central components, then compare tasks within a model to assess task specificity.

Introduce each challenge before its corresponding approach. The first challenge concerns identifying behavioural phases. The second concerns choosing a level of description for internal organisation. In the Tigges et al. example, distinguish the functional roles that make up a task-specific computation from the heads occupying those roles. The third concerns deciding what counts as a meaningful difference between checkpoints. Introduce the vertices and edges of the influence network in the study design, where the graph can be defined in terms of the intervention. Compare distributions of network measures across phases and hub overlap between pairs of checkpoints. Reassigning task boundaries tests the specificity of the observed separation.

- [x] **P01a** (30 December 2026, in Related work, “From interventions to influence”; the section now follows the three challenges) Explain the distinction at first use. A possible location is “Network representations of neural models” in Related work, after introducing activation sites. A circuit describes how a set of components and their interactions implement a particular computation. An edge in our influence graph records how a downstream activation responds when we replace a source activation. Centrality alone cannot establish what a component computes or whether the task requires it.
- [ ] **P01** Author review of the revised paper, including all three results sections and the two `\elisabetta` notes. Keep the notes unless the author asks to remove them.
- [ ] **P02** After review, restore black Results prose with `\greyresultsfalse` and check the remaining JAIR publication placeholders.
- [x] **P03** (30 December 2026) The whole paper now uses the notation introduced in “Estimating and labelling phases” (`sec:methods-phase-estimation`). The text before that subsubsection stays free of symbols. Keep new text consistent with the lists below.
  - Notation: models $\onemodel\in\mathcal{M}$, tasks $\onetask\in\mathcal{T}$ (script lowercase, macros `\onemodel` and `\onetask` in the preamble, because `\mathcal` has no lowercase letters), setting $(\onemodel,\onetask)$; checkpoint index $t=1,\dots,T$, where $T$ is the last checkpoint; trajectory $\mathbf{y}^{(\onemodel,\onetask)}$, written $\mathbf{y}=(y_1,\dots,y_T)$ within one setting; boundaries $b_1<\dots<b_K$ with $b_0=1$ and $b_{K+1}=T+1$; phase $\mathcal{P}_k=\{t: b_{k-1}\le t<b_k\}$ of size $n_k$; slope $\beta_k$, residual variance $\sigma_k^2$, local median $\tilde y_t$ (outlier step), second difference $d_t$, local standard deviation $s_t$, local variance $\bar s_k^2$ with weight $\nu=3$, fitted score $\hat y_t$, criterion $\mathcal{C}$; transition zone $[b_k^-,b_k^+]$. A *cut* is a candidate value of a boundary.
  - Networks: admissible pairs $\mathcal{A}$, measured pairs $\mathcal{A}_t$; modules $\mathrm{Attn}_l$, $\mathrm{FF}_l$; source $i$, targets $j$, $j'$; activations $\mathbf{a}_{jteph}$; similarity $S_{ijt}$, weight $w_{ijt}$, graph $G_t^{(\tau)}$; network measures $\mathbf{x}_t$ with means $\bar{\mathbf{x}}_{\rm early}$, $\bar{\mathbf{x}}_{\rm late}$ and projection $\pi_t$; shortest paths $g_{ij}$; PageRank $\rho_v$; component type $c$; hub set $H_t$; phase labels $\lambda$, $\lambda'$ in $D$ and $\Delta$.
  - Vocabulary: write *residual variance* or *local standard deviation*, not *noise*. The models compared have a *separate* variance per phase or a *common* one. A *cut* is what the search proposes. What the stability check retains is a *boundary* (firm or a transition zone). *Fluctuation* refers to the network measures.
  - Scores (Experimental setting): prompt $e$, logit $\ell_e(v)$, probability $p_e(v)$, task score $\phi_e$, target and foil $v_e^+$, $v_e^-$, correct and incorrect sets $\mathcal{V}_e^+$, $\mathcal{V}_e^-$. Averaging over prompts gives $y_t$.
- Keep “head outputs” (`attn.z`) for the single site per layer covering all heads before the output projection. The proposed alternative “attention output (z)” has no author approval. A rename would affect the manuscript, figure scripts and dashboard.

## Findings and writing decisions

Connect the checkpoint approach to the three challenges. Pair each numbered challenge immediately with its contribution, marked by an arrow. Match the numbers to the panels in Figure 1. Use descriptive headings and section references throughout the manuscript. Earlier revision records and analysis filenames use the former RQ labels.

Introduce phase detection as a problem of definition as well as identification. Explain that what counts as a training phase is unsettled before describing the criteria used in the study overview and methods.

**Author preference for the entire manuscript (30 December 2026).** Avoid scattered sentences. Make the logical progression explicit in every section, including captions. Develop one idea per paragraph, connect it to what precedes it and show why the next step follows. Explain the problem a method addresses before describing the procedure. In Results, make clear what each comparison tests, what the evidence shows and how that motivates the next comparison. Keep related observations together and state the link between them. Use transitions that express the actual reasoning, and avoid strings of isolated facts or repeated summaries.

**Number format (author preference, 30 December 2026).** Do not separate thousands with a comma. Write 1000, 10000 and 143000, not 1,000, 10,000 and 143,000. This applies to the whole manuscript, including captions, tables and figure labels. The abbreviations on figure axes (1k, 10k) are fine.

Describe training and report negative findings directly. A replacement establishes an effect on an activation within a fixed model. Associations between network change and behavioural phases remain observational. Write sections in full. The author has set no length limit. Verify new references against the original publication or Crossref before adding them to `sample-base.bib`. The analyses are complete. Keep the reported numbers and avoid new runs unless requested.

| Analysis | What the paper reports |
|---|---|
| Behavioural phase detection | Derive phases from the performance curve alone. Connected lines with separate noise per phase predict held-out checkpoints slightly better than constant levels. The most frequent complete sequence is start, fast rise, slow rise and plateau, in 11 of 50 settings. |
| Component influence networks | By the onset of the fast rise the network has already undergone substantial change. The timing suggests a shared early reorganisation. There is little evidence that the network consistently leads individual tasks from checkpoint to checkpoint. |
| Network similarity within and across phases | Networks distinguish start, fast rise and later phases. Slow rise, plateau and fall overlap substantially. Borrowing another task’s boundaries within the same model yields almost the same separation. Receiving hubs change abruptly around the fast rise and sending hubs more gradually. Hub composition varies with centrality, size and replacement. |

- Use **P(correct)** and **task score**. Follow Tigges et al. for four tasks and use the withheld token’s log-probability for induction. Avoid “logit margin” and accuracy. Induction has no accuracy measure here.
- Use **global mean at 0.85** as the main configuration. Report position-specific mean at 0.95 and resampled donor at 0.95 separately. Never average configurations. Keep the disclosure in the influence-network results that zero replacement was tried first, ranked first and was excluded after inspection. Omit other zero results from the paper. Zero remains available in the dashboard.
- Keep **hubs**, **sending hubs** and **receiving hubs**. For simplicity we borrow the term from the social science literature on networks (Goldenberg et al., 2009). Define it before Figure 1 and distinguish our broader use across six centralities from the social tie count in that example. Select hubs separately at each checkpoint for each measure, up to and including the elbow of the ranked curve. The 95th percentile is a stricter sensitivity check only.

## Files and verification

The workspace root is `/Volumes/SandiskSSD/learning-dynamics`. Paths in this section are relative to that root.

- The paper is in `paper/` on `main`. Keep `old_main.tex` and `old_rq_sections.tex` as uncompiled history. The former `paper-phases` checkout was merged and removed on 29 December.
- The phases dashboard and plans are in `code/nnets-phases/` on `phases-first`. The integration branch is `expand`. Check the current branch state before any integration. Push or merge only on request. Preserve unrelated edits in `code/nnets-transformers/`.
- Results live outside Git in `code/nnets-transformers/artifacts/phases-first-20261229/`. Check numbers there against `paper_figures/rq3_numbers.txt`, `hubs/table.txt` and `hubs/component_types.txt`. Some saved files include zero replacement and older thresholds.
- In the results folder, use `paper/` for RQ1, `networks/draw.py` for `network_configurations.pdf` and `paper_figures/` for the other plots. **The phase fit and cut search (`fig:phases-example`, now Figure 5) use the newer renderer in the paper checkout, `paper/figures/phases_example.py`.** The archived `paper/phases.py` writes an older version. Copy the selected PDFs into the manuscript’s `paper/images/` by hand, renaming `paths.pdf` to `training_paths.pdf`.

- Figure 1 uses the renderer `paper/figures/intro_lens.py`, adapted from the renderer in `artifacts/intro-network-20261229/`. It reads the saved phase fit and network exports for Pythia-1B on greater-than. Six marked points on the performance curve lead to small illustrative graphs with a shared component-colour legend. The aligned hub grids below use the measured networks at those checkpoints and have a separate, centred legend.

### Python environment (always use this one)

Do not search for or create another environment. `code/nnets-phases` has none of its own and uses the one in the main checkout, for the dashboard, the analyses, the tests and the paper figures.

```bash
C=/Volumes/SandiskSSD/learning-dynamics/code
PY="$C/nnets-transformers/.venv-dashboard/bin/python"   # Python 3.11 with numpy, pandas, pyarrow, scipy and matplotlib
export PYTHONPATH="$C/nnets-phases/src"
```

If a library is missing, install it in this environment. Matplotlib is pinned to 3.10.6 because the figures were made with that version. To redraw a figure:

```bash
cd /Volumes/SandiskSSD/learning-dynamics/paper
"$PY" figures/phases_example.py "$C/nnets-transformers/artifacts/phases-first-20261229"
```

### Build without interfering with the editor

The editor builds `paper/main.pdf` automatically. Run the following in a separate temporary directory for verification. A direct pdfLaTeX and Biber build avoids the incomplete references previously seen with `latexmk -outdir`.

```bash
cd /Volumes/SandiskSSD/learning-dynamics/paper
B=$(mktemp -d)
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$B" main.tex
biber --input-directory "$B" --output-directory "$B" main
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$B" main.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$B" main.tex
grep -aEc 'undefined|^!' "$B/main.log"  # expect 0
```

### Diagram of the split search (replacing outliers, starting splits, improving the splits)
One worked example in a figure with three numbered rows, instead of pseudocode, at the user's request (30 December 2026). `paper/figures/method_search.py` writes `paper/images/method-search.tex` from a simulated trajectory with the actual procedure; run it with `"$PY" figures/method_search.py` and the environment above. It estimates r from the last 15 of the 48 checkpoints, since the last 60 would include the rise. A split is **b** = (b_1, …, b_K), starting splits are **b**^(K); q_t is the typical deviation used for outliers.

### Diagram of the stable cuts (firm, transition zone, dropped)
`paper/figures/method_selection.py` writes `paper/images/method-selection.tex`: a simulated trajectory of 80 checkpoints with its 40 refits, from the actual procedure (r from the last 25 checkpoints). It replaced `images/method-phases.tex`, which `main.tex` no longer uses.

### Simulations with varying residual variance
Appendix A.1 ("Cuts under a changing residual variance") reports them. Rates: `choose_fit/simulated.csv` in the artifacts folder, noise "as in real curves". Whether the cuts follow the variance: `scripts/phase_robustness/varying_variance.py`.

### Check of the 60 late checkpoints used for the autocorrelation r
The numbers for 40 and 80 checkpoints in Results ("Robustness") come from `python -m nnets_transformer.phases window`, on branch `expand` (`src/nnets_transformer/phases/window.py`). Results and the exact command: `code/nnets-transformers/artifacts/phases-first-20261229/robustness/tail_check/README.md`.

### Inspect saved results in the dashboard

Check [the local dashboard](http://127.0.0.1:8060) first. If it is offline, start it from the phases checkout on the Mac.

```bash
cd /Volumes/SandiskSSD/learning-dynamics/code/nnets-phases
M=/Volumes/SandiskSSD/learning-dynamics/code/nnets-transformers
PYTHONPATH="$PWD/src" "$M/.venv-dashboard/bin/python" -m nnets_transformer.phases serve --exports "$M/exports/full" --log-root "$M/logs"
```

Leave the terminal open for automatic reloads. Add `--port 8061` if 8060 is occupied. Select the configuration in the graph tabs’ “network” menu. The older dashboard is a separate program and its regressions are outside this paper.

## Revision history

- [x] **P00i (30 December 2026)** At the author's request, replaced “Experimental design” and “Longitudinal methods” with the classical order: Methods (Section 3), then Experimental setting (Section 4: models, tasks, behavioural scores, network configurations). Controls and robustness checks now sit in Methods with the step they test. Keep this arrangement. Equations, table data and reported numbers are unchanged, and no analyses were rerun.
- [x] **P00h (30 December 2026)** Revised the full manuscript for continuity from the abstract through the conclusion, including figure captions. Recorded the author's preference for explicit reasoning throughout. Preserved the three research questions, all displayed equations, table data, citations, figure sources and both author notes. The 41-page isolated build matches the editor PDF in text. No unresolved references or overfull boxes. Inspected pages with vertical spacing warnings and the author notes. The phase fit is now Figure 5 because of the earlier addition of the introductory figure.
- [x] **P00g (30 December 2026)** Reframed the third challenge and RQ3 around graph comparisons across checkpoints. Kept task specificity as a follow-up test. Checked the distinction between phase distributions and pairwise hub overlap against the methods and verified the 38-page build.
- [x] **P00f (30 December 2026)** Moved the three challenges ahead of the study design in the introduction. Verified their order and the Figure 1 reference in the 38-page build. No unresolved references or overfull boxes.
- [x] **P00e (30 December 2026)** Introduced phase detection before component influence, preserving the numbered approaches in the opening. Checked the definition against RQ1 and verified both passages in the 38-page PDF with no unresolved references or overfull boxes.
- [x] **P00d (30 December 2026)** Restructured the opening around two complementary approaches. The introduction separates varying conditions across runs from following checkpoints within a run. Figure 1 motivates the comparison across tasks. The isolated 38-page build resolves the figure and citations with no overfull boxes.
- [x] **P00c (30 December 2026)** Defined hubs in the introduction, added the verified Goldenberg et al. citation to `sample-base.bib` and clarified the selection rule in RQ3 against `analysis/longitudinal.py`. The 38-page build resolves the citation and has no overfull boxes.
- [x] **P00b (30 December 2026)** Replaced the opening question in the introduction with the motivation for studying training dynamics. Verified the Biderman et al. citation and Figure 1 in the 38-page build. The editor PDF text matches the isolated build, with no unresolved references or overfull boxes.
- [x] **P00 (30 December 2026)** Integrated the polish handoff, revised the opening and aligned related work, intervention wording and limitations with the scope above. Checked the manuscript prose and built the PDF separately with pdfLaTeX, Biber and two further pdfLaTeX passes. No undefined references, errors or overfull boxes.

The following entries preserve the development of the analyses, including discarded configurations. Use the decisions above for the current manuscript.

## RQ1. How can we identify training phases? (draft written)
- [x] Method: definition of a phase, score of a split, search, certainty of each cut, labels, how fits are assessed.
- [x] Results: one example (IOI 1B), choice of the fit, phases in all 50 settings, order of phases, robustness, shared timing.
- [x] Figures `phases_example.pdf`, `phases_all.pdf`; tables of fits and of robustness.
- [x] Choose the fit again with a cleaner experiment (user, 29 December): methods differ in one thing at a time, no obligation to keep the current one. `scripts/phase_robustness/choose.py`.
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
- [x] Scores: P(correct) and the task score. The task score is the one of Tigges et al. 2024 (logit difference for IOI and pronouns, probability difference for greater-than and SVA; checked in their paper) and our log-probability for induction. Do not call it logit margin. No accuracy (induction has none). For greater-than and SVA, P(correct) = (1 + score) / 2, so the phases are the same.
- [ ] Review by the user.

## RQ2. How can we represent the flow of influence, and how does it evolve? (draft written)
**Method**
- [x] Residual stream as the channel through which components communicate: shorten "The residual stream as a communication channel", "Virtual weights" and "Bandwidth" from `old_main.tex` (lines 255 to 268), citing Elhage et al. 2021.
- [x] How the networks are built: keep "Interventions and influence graphs" from the current text.
- [x] Size: why edges per node and comparison with random graphs.

**Results: experimental setup**
- [x] Run the network measures on all the data of the first dashboard: 6 activation replacements (the 2 matched-donor ones do not exist for induction) and 21 thresholds. Comparing with random graphs took about 75 s for one configuration, and about 2 minutes for four others together.
  Done on 29 December for all replacements and thresholds: `run_networks.sh`, output in `networks/`. Matched donors have usable networks at only 7 of 21 thresholds, the resampled donor at 19. In a first test, matched-donor noising left IOI almost without edges below threshold 0.95.
- [x] Select the configuration using the radar axes for network quality only, covering usable networks, stability at neighbouring thresholds, agreement with the other configurations. Differences between phases, tasks and sizes are shown but not used to choose, because they are the results.
  - **Radar computed (29 December):** `networks/radar.py` (shifts of every metric), `networks/choose.py` (axes and rule), `networks/draw.py` (figure), definitions fixed in `radar.py` before the results. A usable network connects at least half of the components and has under 90% of the possible edges; a usable configuration has at least 90% of those in every task.
  - 27 of 126 configurations are usable: zero replacement .05 to .95, global mean .70 to .95, position mean and resampled donor only .95, matched donors none.
  - Zero replacement at .85 is best overall (0.85, then .90 with 0.84), with phases from either score. Added after the first look, because it is fairer to the global mean: agreement at the same threshold only. Same winner (zero .85 and .90 at 0.86); global mean .85 is next after zero .80 with P(correct), and third with the task score. The configuration used so far, global mean .90, has 0.77 there.
  - (Superseded, see the decision below) Confirmed by the user (29 December): zero replacement at .85 is the main configuration; global mean .85, position mean .95 and resampled donor .95 are analysed separately. Results in `configurations/<name>/`, comparison in `configurations/compare.txt`; menu "network" on the three graph tabs. The results of global mean .9 stay in the root of the artifacts folder.
    - **Hold in all four:** start, fast rise and later phases have different graphs, while slow rise, plateau and fall cannot be told apart; the phases of another task separate them equally well; the graph is ahead of the score at the first fast-rise checkpoint (median 40 to 56% of its way, score 1%; 41 to 45 of 46 settings).
    - **Does not hold in all: "size matters most".** True with zero and global mean. With position mean and resampled donor the task counts about as much over all metrics from the fast rise on, and clearly more for topology (slow rise: task .52 and .49, size .28 and .27; unit: distance between two random phases). It is the replacement, not the threshold: zero and global mean at .95 still show size first (`configurations/same_threshold.txt`; 5 random graphs instead of 10).
    - **Clear changes shared by at least half of the settings:** 20 step and metric pairs in at least one of the four, none in all four, none reversed. The number of tested settings per step is 45, 29, 24 and 14. More edges per node after the fast rise is common only with zero and global mean.
    - **Following the learning of the own task:** no metric with zero, position mean and resampled donor; three with global mean .85 (closeness-out and out-strength medians, queries among in-strength hubs).
    - **Why the replacement matters (step 1, existing data only; `replacement_check/`):** prompts. Variation = how often two prompts of the same length have different tokens at the same position (induction .94, IOI .67, SVA .66, pronouns .36, greater-than .31; pronoun and SVA prompts are the released ones, the others drawn again from the generators). Position mean: distances between tasks follow the difference in variation (from step 4,000 r .96, p .008; untrained model r .78, p .025) and edges per node follow variation in 10 of 10 sizes. Resampled donor: only partly (edges p .042, distances r .30, p .18). Zero and global mean: no relation. No single task carries the effect. So statements about tasks rest on zero and global mean; comparisons between phases or sizes of the same task are valid for all, because the prompts are the same.
    - No new model runs for this (user: another method is not affordable).
    - **Standing in the literature:** matched prompts are recommended most (Zhang and Nanda 2024) but give at most 15% usable networks here and do not exist for induction. Then mean and resampled activations (Wang et al. 2023; Miller et al. 2024). Zero is common but criticised as arbitrary and out of distribution. That advice concerns isolating behavioural effects. Comparing networks across tasks poses a different problem.
    - [x] Decision of the user (29 December, evening): **global mean .85 is the main configuration**; zero .85, position mean .95 and resampled donor .95 are repeated as checks. Dashboard default changed.
    - [x] Radar without zero (user: do not list replacements the literature does not accept). `networks/choose.py nozero`, `choose_nozero.txt`: 8 of 105 configurations usable; global mean .85 first (0.64), then .90 (0.63) and .95 (0.62), resampled donor .95 0.58, position mean .95 0.54. With the task score: .95 0.68, .90 0.67, .85 0.66. At .95 only, no stable winner. The paper says that zero ranked first and was left out after seeing this.
    - Averaging without zero: 0 of 35 common changes reversed with P(correct), 1 of 39 with the task score (closeness-out mean, fast rise to plateau). Still no averaging; the paper now asks that the rule holds for both scores (added after seeing this result, before the text was written).
    - **Graph before score, with AR(1) removed (asked by the user; `configurations/lead_ar1.py`):** levels correlate .81 to .85, residuals at most .14 to .16, with the graph two checkpoints ahead; the same with the score of another task of the model (.13 to .17). From step 1,000 all lags are between .02 and .08, no direction. So the lead is one early, shared reorganisation, not a checkpoint-by-checkpoint relation with the task.
    - To state in the paper: zero replacement can push the model into states it never reaches normally.
  - Averaging fails the rule: 3 of 61 common changes reverse with P(correct), 7 of 70 with the task score. Clearest: from slow rise to plateau, edges increase in 11 usable configurations and decrease with zero replacement at .25 and .30. So: separate analyses. At .95 the replacements agree only partly on how metrics shift (correlation .39 to .59 over all metrics; .23 to .62 for topology).
  - The two scores never give opposite common changes (333 compared, 181 common with both; correlation of median shifts .96).
  - Metrics relative to random networks use 5 random networks here and 10 in the dashboard; shifts correlate .997, all other metrics are identical.
- [x] Averaging is all or nothing (user): average over configurations only if no common change reverses direction between usable ones; otherwise separate analyses. No partial averages.
- [x] Report comparisons across experimental settings separately for the three retained configurations.
- [ ] Review by the user.

## RQ3. How do networks differ between phases?
- [x] Method and results written (29 December), with global mean .85 in full and a table for the other three. Figures and numbers: `paper_figures/rq3.py`, `rq3_numbers.py` and `.txt`.
- Main statements: start, fast rise and later are different, slow rise, plateau and fall are not (difference .01); another task's phases separate the networks equally well; edges per vertex rise from slow rise to plateau only with global mean and zero; size matters more than task only with global mean and zero; three measures follow their own task with global mean, none with the others (hint).
- [x] Old regressions, lag analysis and hub text moved to `old_rq_sections.tex` in the paper folder (not compiled). The two notes of the user are kept in RQ3; in the first, the suggestion now speaks of networks following their own task instead of adjusted R2.
- [ ] Review by the user.
- [x] Hub analysis (step 4 of [phases-first-plan.md](phases-first-plan.md)): method, results, `tab:hub-identity`, `hub_matrices.pdf`, `hub_matrices_centralities.pdf`; also `training_paths.pdf` (tasks x sizes with averages in the margins).
- [x] Intuition of a hub for each centrality (`tab:hub-intuition`), and component types of the hubs (`hub_types.pdf`, `hub_depth.pdf`). The sentence that zero was tried first and ranked first is back in the paper (user, 29 December 2026).
- [x] **Correction:** the text said hubs are above the 95th percentile. All hub metrics use the elbow of the ranked centrality; text corrected, numbers unchanged.
- [x] **Zero replacement removed from the paper** (user, 29 December 2026): text, tables and figures now cover global mean .85, position mean .95 and resampled donor .95. 17 changes common in at least one, none in all three, none reversed. Versions with zero: `paper_figures/with_zero/`. Zero stays in the dashboard.
- **Phases of the network's own curve (exploratory, not in the paper; `network_phases/`):** the finder of RQ1 on the way from start to end. 3.2 cuts per curve, as for the score (3.3). A cut of the score has a cut of its own network within 3 checkpoints in 43% of cases, and of another task's network in 47%: no link to the own task. Networks of two tasks of the same model share cuts in 49%, of two sizes on the same task in 43%. One curve per network hides changes across that direction.

## At the end
- [x] Abstract, introduction, discussion, limitations and title revised in the manuscript pass below.
- [x] Remove the superseded regressions, lag analysis, PELT with HMM and their tables.

## Log
- **29 December 2026, night:** global mean .85 as main configuration, radar without zero, RQ3 written.
- **29 December 2026, evening:** user's answers on the fit, the scores, the configuration and averaging added above. Paper text has no length limit.
- **29 December 2026:** plan and draft of RQ1. The method was revised after looking at the curves, and the text says so. References added after checking them on Crossref: Killick 2012, Truong 2020, Muggeo 2003, Schwarz 1978.

## Hub types by layer and over training (29 December 2026)

- Figure 9 now has a second panel with the types over training (135 checkpoints shared by all settings). Figure 10 is replaced by the dashboard's layer map with one row per model size, averaged over tasks: one map for the start, one for slow rise and plateau.
- Correction: "receivers are hardly specialised at first" holds only up to 2.8B. There, over 90% of components are in-strength hubs at step 0, because the elbow separates hardly any. In 6.9B and 12B only 8% are, mainly head outputs and rotary queries and keys of the first layers.
- This exists before training. It is as clear with the position mean, but weaker with the resampled donor (70% in 6.9B, 37% in 12B).
- Script: `paper_figures/hub_types.py` in the artifacts folder.

## Manuscript revision (29 December 2026)

- [x] Reframed the title, abstract, introduction, related work and behavioural measures around shared versus task-specific change. The unit of comparison is a model--task setting. The two score definitions are retained.
- [x] Revised the figure captions and added descriptions. Results prose is temporarily grey with a switch in the preamble. Added editable TikZ schematics for graph construction, phase support and task reassignment. The additional paired plot uses the all-measures dashboard grid and the saved estimates in `paper_figures/rq3_numbers.txt` (global mean 0.85). No analyses were rerun.
- [x] Revised the experimental design and longitudinal methods against the implementation. Clarified the final ten-checkpoint median, preprocessing before cross-validation, graph projection, PCA, task contrasts and hub identity normalisation. Retained the label “head outputs” for the whole layer site.
- [x] Revised RQ1 and RQ2 results, including the small advantage over constant levels, calibration and timing controls, post hoc intervention choices and prompt effects.
- [x] Revised RQ3 and hub results and wrote the discussion, limitations and conclusion. The analysis distinguishes changes within settings from separation between settings, and observed hub overlap from overlap expected by type. The original author notes remain.
- [x] Verified the 36-page draft at paper commit 48fc558 with pdfLaTeX, Biber and two further pdfLaTeX passes in a temporary build directory. No unresolved references, errors or overfull boxes. The editor PDF text matches. Checked all 17 captions and descriptions, unchanged table numbers and both author notes. Existing note spacing warnings remain. Dashboard log in the main checkout at logs/phases-serve/20261229T234052-a368c273ff/.
- [ ] Author review of the revised paper. Restore black Results prose with `\greyresultsfalse` in the preamble when ready. JAIR publication metadata still has placeholders.

## Figure 4 revision (30 December 2026)

- [x] Panel (a) enlarges checkpoint spacing through step 18,000, labels the five phases and the transition zone directly, and retains the IOI criterion curve. Panel (b) shows the penalised score relative to each setting's minimum for zero through eight cuts. The white dots show the original selection before the boundary stability check. Of the 50 settings, 26 select three cuts and 17 select four. The constrained diagnostic minimum agrees in 49 cases. For SVA at 2.8B the four-cut fit is 0.069 points lower than the selected three-cut fit. All original selections and analyses remain unchanged.
- [x] The new renderer for Figure 4 is `paper/figures/phases_example.py` in the paper checkout. It reads `splits/numbers.json`, `cuts.json` and the saved score series from `artifacts/phases-first-20261229`. Use the separate renderer for this figure as the archived `paper/phases.py` also writes the old version.
- [x] Paper commit e1138f7. Verified Figure 4 on page 16 in the 37-page PDF with pdfLaTeX, Biber and two further pdfLaTeX passes. No undefined references or overfull boxes. The editor PDF text matches.

### Robustness of the phases: now in Appendix A (30 December 2026)

- `main.tex`, after the bibliography as in the JAIR template: A.1 compares models of a phase, A.2 tests the recovery of the boundaries. Each check is followed by its result, and Tables `tab:phase-models`, `tab:phase-fit` and `tab:phase-robustness` are there.
- The main text keeps a short description in Methods ("Robustness checks") and a summary in Results ("Robustness of the phases"). If a number changes, update both the appendix and the summary.
- Methods 3.1 has one subsubsection per step instead of "Estimating and labelling phases".
- The scripts behind the appendix are tracked on `expand` in `scripts/phase_robustness/`; its README lists the command for each check. Their results stay in the artifacts folder.
