"""Info-icon copy for the research-question tabs.

Every analysis gets three fixed fields so a reader always sees the method, the intuition, and
how to read the result. Kept in one place so the text is reusable and testable; the callbacks
render HELP_TEXT[key] behind an ⓘ toggle (the pattern the Overview tab already uses).
"""

HELP_TEXT = {
    "rq1_regression": {
        "method": "One multivariate time-series model per (task, model size): y = behavioral score, "
                  "X = the topology metrics from the Overview tab (graph-level features plus each "
                  "centrality metric's mean and median). X is z-scored and both sides are prewhitened, "
                  "then fit by ordinary least squares. The table collects every setting at the selected "
                  "threshold and ablation — one row per task; columns lead with the adjusted R² (how much "
                  "topology explains), then one group per coefficient type, each split by model size. The "
                  "Predictors control limits the columns to predictors significant in at least one setting "
                  "(switch to 'all' to show every predictor).",
        "how": "Prewhitening removes the shared training trend so a coefficient reflects genuine "
               "co-movement rather than both quantities rising over time. The 'first difference' option "
               "subtracts each step from the next; 'AR(1) residual' instead removes each series' own "
               "one-step-lag component (the residual of regressing xₜ on xₜ₋₁), stripping autocorrelation "
               "as well as a linear trend; 'raw levels' applies no prewhitening, correlating the original "
               "non-stationary series (shows overall association but is confounded by the training trend, "
               "so coefficients are usually inflated). Standardizing X makes coefficients comparable.",
        "read": "Significant coefficients (|t| > 2) are sign-coloured (blue positive, red negative), bold "
                "and starred; non-significant ones are shown muted and unshaded, so the robust signs lead "
                "over raw magnitude. The (x/tot · +p −n) next to each coefficient name in the header "
                "counts in how many of the table's configurations (task × size) that predictor is "
                "significant, and how many of those significant coefficients are positive and negative. "
                "Empty cells are read by their marker: “·” = aliased (that predictor "
                "is collinear with a kept one, so read its effect from the kept group-mate — e.g. density "
                "via num_edges, out_strength via in_strength, pagerank via active_nodes); “×” = constant "
                "(no variation in that setting); a shaded-grey cell = no data for that size/task; and “—” "
                "in the adjusted-R² column = a constant behavioral score (nothing to explain, e.g. a "
                "frozen run). Hover any cell for the detail. Trust the joint adjusted R² and the sign more "
                "than any single coefficient. Scroll horizontally for more sizes.",
    },
    "rq1_equations": {
        "method": "The same regressions as the table, written out as one equation per (task, model "
                  "size): prewhitened behavioral score = Σ β · prewhitened topology metric, with "
                  "standardized coefficients β. Only predictors kept in that setting's full-rank fit "
                  "appear; aliased and constant ones are listed in the equation's tooltip.",
        "how": "Each metric has its own colour (mean and median of a metric share it), so a predictor "
               "can be followed across tasks and sizes. Terms whose |t| ≤ 2 are greyed out; terms "
               "keep the table's predictor order so equations line up.",
        "read": "Read across a task's rows to see whether the same metrics, with the same sign, drive "
                "the fit at every size; the right column gives adjusted R² and how many kept terms are "
                "significant. Hover a term for β and t.",
    },
    "rq1_fit_quality": {
        "method": "Adjusted R² of each setting's topology regression plotted against model size "
                  "(parameters) and against final task performance (the oriented behavioral score at "
                  "the last checkpoint, min-max scaled within each task because score units differ "
                  "by task). The note below gives stratified Spearman correlations: each variable is "
                  "ranked within its task, then ranks are pooled across tasks.",
        "how": "If topology explains behavior better in stronger models, adjusted R² should rise with "
               "size and with performance. In the Pythia suite bigger models are also better, so size "
               "and performance are nearly collinear; the partial rank correlations (performance "
               "controlling for size, and size controlling for performance) indicate which of the two "
               "carries the association.",
        "read": "Each line is one task across sizes; the legend gives that task's own ρ with size and "
                "with performance (n = number of sizes, so single-task ρ is noisy). Read the pooled ρ "
                "and its p-value in the note. Settings are not independent across thresholds and "
                "ablations, so compare the pattern across selectors rather than counting p-values.",
    },
    "rqth_coefficients": {
        "method": "The coefficients of the topology + hub regression in the table, collected by "
                  "coefficient type over all tasks and model sizes. 'Selected threshold & replacement' "
                  "uses only the fits in the table, one per (task, model size). 'All settings' refits the "
                  "same regression at every threshold and replacement and pools all fits with equal "
                  "weight. Score and prewhitening follow the selectors in both.",
        "how": "Predictors and score are z-scored, so a coefficient is the change in the score, in "
               "standard deviations, per standard deviation of the predictor with the others held "
               "fixed; sizes are comparable across rows. A predictor counts only in the fits that kept "
               "it (not constant, not collinear with an earlier one), so rows can rest on different "
               "numbers of fits. A coefficient is significant when |t| > 2, as in the table. Rows are "
               "ordered by the number of significant fits, then by the mean absolute value of all "
               "coefficients, largest first.",
        "read": "Blue is the distribution of all coefficients, brown that of the significant ones. Every "
                "curve is scaled to its own peak, so heights say nothing about how many fits are behind it: a "
                "brown curve can rest on one or two fits, so read it with the counts. The two lines of numbers follow the same colours, and 'significant "
                "in' counts the significant fits among those that kept the predictor. Under 'All settings' a "
                "fit is one task, size, threshold and replacement; hover for the count of distinct (task, "
                "size) settings. The significant values are selected for being far from zero, so their mean "
                "overstates the typical effect: read it with the count. Compare "
                "positions and widths across rows, not heights. Mean and "
                "median of the same centrality are often strongly correlated: their coefficients can be "
                "large and opposite, so read them together. Pooled fits share the same runs, so they are "
                "not independent samples. 'Hub share' is the fraction of the hubs, ranked by the centrality "
                "in brackets, that are of that component type."},
    "reg_ev_grid": {
        "method": "The topology + hub regressions of the table, at the selected threshold and replacement only. "
                  "Each bar is one (task, model size) fit and its full height, 100%, is the variance that fit "
                  "explains (its R²). It is split over the predictors with Johnson's relative weights. "
                  "Predictors with |t| > 2 have a colour each; all the others are summed in grey.",
        "how": "The predictors are correlated, so their parts of R² are not unique. Relative weights replace "
               "them by the closest set of uncorrelated variables, split R² over those, and hand it back "
               "according to how strongly each predictor correlates with them. The parts are never negative "
               "and sum to R². The 'overall' plot above uses β × correlation instead, which can be negative, so "
               "the two rankings can differ.",
        "read": "A colour is the same predictor in every bar: the hue is its family, the shade the centrality. "
                "The number above a bar is the adjusted R²: 100% of a small R² is still little, so read it "
                "first. Compare the coloured height (how much the significant predictors carry) and whether "
                "the same colours return across sizes and tasks. Significance and share are different things: "
                "a predictor can be significant with a small share. A large grey part means that the explained "
                "variance is spread over predictors that are not individually significant, as happens when "
                "they are correlated. Hover for the exact share, β and t; click a legend entry to hide it "
                "(the bars then no longer reach 100%)."},
    "reg_sig_overlap": {
        "method": "For each fit, the set of predictors with |t| > 2. The Jaccard similarity of two sets is the "
                  "number of predictors in both divided by the number in either. Left: two tasks compared at "
                  "the same model size, averaged over sizes. Right: two sizes compared on the same task, "
                  "averaged over tasks. The table below lists, for sets of 1, 2, 3, ... coefficients, the set that is "
                  "significant together in the most settings, as in a market basket analysis where a setting is a "
                  "basket and its significant coefficients are the items. Selected threshold, replacement, score "
                  "and prewhitening.",
        "how": "Chance is the similarity expected if each fit's significant predictors were drawn at random "
               "from those it kept, with the same number of them. A pair of fits without any significant "
               "predictor has no similarity and is left out of the mean. In the table the search is exact, and "
               "chance is the count reached by the best set of that size after the same random redraw (mean of "
               "100 redraws); p is the share of redraws in which it does at least as well as the observed set.",
        "read": "0 = no predictor in common, 1 = the same set. The colour scale ends at the largest value "
                "shown, so read the numbers, and compare them with the chance level in the hover and in the "
                "note. The sign of the coefficients is ignored: a shared predictor can have opposite effects. "
                "With correlated predictors a low overlap does not prove that different properties matter, "
                "since significance can move between predictors that carry the same information. In the table, the "
                "brackets give how often each coefficient is positive and negative in those settings: a set "
                "shared with mixed signs is not a shared effect. Larger sets are always in fewer settings, "
                "so compare the count with chance, not with the row above."},
    "reg_best": {
        "method": "The topology + hub regression of this tab, fitted at every replacement × threshold × "
                  "behavioral score. Each outline is one such configuration. The axes are the "
                  "adjusted R² of each task averaged over model sizes; the weak-fit R², the 10th percentile of "
                  "adjusted R² over all task × size settings; "
                  "the threshold stability, the largest change of the mean adjusted R² at the next lower or "
                  "higher threshold; and the fewest checkpoints in any fit.",
        "how": "A configuration is listed only if its fit is defined in every setting and each fit uses at "
               "least the selected number of checkpoints. With few checkpoints the regression has almost as "
               "many predictors as points and reaches an R² near 1 whatever the data. The number counted is "
               "the points in the regression. Prewhitening follows the selector at the top of the tab; the "
               "threshold, replacement and score selectors do not apply, since the plot compares them.",
        "read": "Outward is better on every axis. An axis runs from the worst listed configuration (inner "
                "ring) to the best (rim), with both values under its name, so the shape shows relative "
                "standing, not size of effect. The line pattern is the replacement, the colour "
                "the threshold and the marker the behavioral score. The ten outlines with the largest area "
                "are opaque, the rest transparent; hover for the values. Area rewards being good on neighbouring axes, so it depends on "
                "their order, and its winner can differ from the one with the highest mean R² (in the legend). The scale and the areas change with the minimum. In the table of "
                "exact values, ± is the SD over the settings: when it is much larger than the gap between two "
                "rows, treat them as equivalent. The winner is the best of many configurations, so its R² is "
                "optimistic. Raw levels share the training trend, which inflates R²: do not compare them with "
                "the other prewhitening modes.",
    },
    "rq1_threshold_fit": {
        "method": "The same topology → behavior regression as the table, refitted at every available "
                  "graph threshold for each (task, model size), at the selected ablation and behavioral "
                  "score. The y axis is adjusted R².",
        "how": "The threshold decides which influence edges enter the graph, so it changes every "
               "topology metric. The prewhitening selector above this plot applies to this plot only; "
               "its options mean the same as in the regression above.",
        "read": "Colour is the task; marker and dash are the model size. A flat line means the fit does "
                "not depend on the threshold choice. The dotted vertical line is the threshold with the "
                "highest adjusted R² averaged over all lines (undefined fits count as 0, so a threshold "
                "that leaves most networks empty cannot win on a few settings). The list above the plot "
                "gives the best replacement, threshold and score overall, per prewhitening mode; it does "
                "not depend on the selectors. It is the best of several hundred configurations, so its R² "
                "is optimistic. Settings without the selected replacement are left out. Gaps are undefined fits (e.g. a constant behavioral score). "
                "Hover for the number of points and the share of non-empty networks: fits on mostly "
                "empty networks are not meaningful. Click a legend entry to hide or show that task, double-click to isolate it.",
    },
    "rq1_crosscorr": {
        "method": "The headline 'timing' dot plot summarises, for each topology metric, the single lag at "
                  "which its prewhitened cross-correlation with the behavioral score peaks: one dot per metric "
                  "on a lag axis centred at 0, one panel per task and one pooling every setting (averaged over "
                  "model sizes). Open 'Full cross-correlation heatmaps' for the complete metric × lag surface "
                  "and a per-metric breakdown by model size. Metrics that duplicate another are left out: both "
                  "densities are proportional to the edge count, and mean out-strength equals mean in-strength.",
        "how": "At lag k we pair the metric's change at checkpoint t with the score's change at checkpoint "
               "t + k. 'First difference', 'AR(1) residual' and 'raw levels' control the prewhitening exactly "
               "as in the regression above. Lags count checkpoints, not training steps: checkpoints double "
               "from step 1 to 512 and are 1,000 steps apart from step 1,000 on, so one lag covers very "
               "different amounts of training early and late.",
        "read": "Each dot sits at the metric's peak lag. Right of centre the metric changes first and the "
                "score follows (a possible lead); left of centre the score changes first and the network "
                "reorganizes afterwards, so read it as a possible effect of having learned the task, not a "
                "predictor of learning it; at lag 0 both change together with no order. Colour is the sign of "
                "the correlation there — blue positive, red negative — and the bar spans the contiguous run of "
                "significant lags. A dot is filled when the mean-over-sizes correlation beats its pooled noise "
                "band (the rms of the per-size ±1.96/√n_eff bands divided by √#sizes — a test of a consistent "
                "effect), and hollow when it does not. Dot size grows with |r|, so strong effects read large "
                "and weak ones small. This pooled test is more sensitive than, and can differ "
                "from, the per-setting stars in the tables above — a table can star a single size that the "
                "pooled dot leaves hollow, and the regression table uses |t|>2 from the joint fit, a different "
                "statistic. Hover for the peak r and its "
                "significance. In the heatmap drill-down a star marks cells beyond the band (first figure: at "
                "least half the settings, its scale narrower than ±1 because averages are small, so a cell can "
                "be starred with a mean near 0 when settings disagree in sign; second: a single setting). With "
                "many lags and metrics some peaks are expected by chance, and a lead does not establish a cause.",
    },
    "metric_comovement": {
        "method": "Prewhitened lag-0 correlation between every two metrics of a setting: topology, hub turnover "
                  "and hub composition (the predictors of the regression). Each pair uses the checkpoints where "
                  "both metrics are defined. The aggregate view averages the correlation over all tasks and sizes "
                  "at the selected threshold and ablation.",
        "how": "Metrics that carry the same information move together, so the regression cannot tell their "
               "effects apart. The behavioral score plays no part here.",
        "read": "Red: the two metrics rise and fall together; blue: one rises when the other falls. Lines "
                "separate the metric families. Hover for the value and, in the aggregate, its SD and the number "
                "of settings behind it. The hub shares of one centrality sum to 1, so they tend to be negatively "
                "correlated by construction. Metrics that never vary, or duplicate another one, are left out.",
    },
    "metric_pairs": {
        "method": "Prewhitened lag-0 correlation of each metric (topology, hub turnover and hub composition, the "
                  "predictors of the regression) between two settings, on the checkpoints where both define it. The aggregate view uses every pair in the grid: across tasks, each "
                  "column is a model size and averages all pairs of tasks at that size; across sizes, each "
                  "column is a task and averages all pairs of sizes on it. The last column pools all pairs. "
                  "The other view compares only the selected setting with its siblings and keeps the selected "
                  "setting's own column, which is 1 by construction.",
        "how": "If a metric evolves the same way in both settings, their prewhitened trajectories correlate; "
               "if the network organizes differently, they do not. The behavioral score plays no part here.",
        "read": "Aggregate view: the number is the mean correlation; hover for the range over pairs and the "
                "share of pairs beyond their noise band. Warm cells mean the metric follows a similar path "
                "whatever the task (or size); values near 0 mean paths differ or disagree in sign. Pairs share "
                "settings, so they are not independent. Selected view: a star marks a correlation beyond the "
                "noise band.",
    },
    "rq2_turnover": {
        "method": "Hub turnover (churn = 1 − Jaccard between consecutive upper-tail sets) vs the "
                  "behavioral score. The line plot shows the two series for the selected setting; the "
                  "table and per-task heatmaps below are the actual result — the prewhitened "
                  "cross-correlation of churn against score for every task, model size and centrality "
                  "metric (first-differenced).",
        "how": "Churn measures how much the hub set is reshuffled between checkpoints; we correlate that "
               "reshuffling with performance change at each lag. The quantile selector sets the hub set; "
               "checkpoints where churn is undefined (the first one, and those where both hub sets are "
               "empty) are left out, not counted as 0; "
               "the table collapses the relationship to the lag-0 correlation, the heatmaps show the "
               "whole lead-lag profile.",
        "read": "The table's first column group is the overall hub turnover: churn averaged over the "
                "centralities at each checkpoint, then correlated with the score. The other groups use "
                "one centrality's hub set each. In the table, each cell is the lag-0 churn↔score correlation (blue positive, red "
                "negative; bold and a star mark cells beyond their own ±1.96/√n_eff band), and the (x/tot · +p −n) "
                "next to each centrality in the header counts in how many (task × size) settings it is "
                "significant, split into positive and negative correlations. Empty cells are read by their marker: “×” = that churn series is constant "
                "in the setting (e.g. a hub set that never changes), so the correlation is undefined — "
                "not 0; “—” = constant behavioral score; a shaded-grey cell = no hub data for that "
                "size/task. Hover a cell for r, its band and its strongest lag. The last column group is the "
                "adjusted R² of the joint regression written out below the table (all centralities' "
                "churn together). In the heatmaps, a "
                "positive lag means hub reorganization leads performance change; a negative lag means "
                "it follows. High churn = the hubs are being replaced.",
    },
    "rq2_turnover_equations": {
        "method": "One joint regression per (task, model size): Δ behavioral score = Σ β · Δ churn of each "
                  "centrality metric's hub set, all first-differenced and z-scored (standardized β). "
                  "As in RQ1, constant and aliased churn series are dropped before fitting so every β "
                  "comes from a full-rank fit; they are listed in the equation's tooltip.",
        "how": "The table above correlates each centrality's churn with the score one at a time; the "
               "equation asks which of them still carries the association once the others are held "
               "fixed (hub sets under different centralities often reshuffle together).",
        "read": "Each centrality keeps one colour across equations; terms with |t| ≤ 2 are greyed out. "
                "The right column gives adjusted R² and how many kept terms are significant; “—” means "
                "a constant score. Hover a term for β and t.",
    },
    "rq2_scree": {
        "method": "Sorted centrality values at the selected checkpoint (a scree curve), with the quantile "
                  "cut, a fixed-k cut, and the automatic elbow marked.",
        "how": "The elbow is the point of maximum distance from the straight line joining the first and "
               "last sorted values — a parameter-free hub-size suggestion. Choosing 'elbow (top-k)' as "
               "the hub-set definition uses exactly this k at every checkpoint.",
        "read": "The ACTIVE label marks whichever cut defines the hub set actually used in the turnover, "
                "composition and overlap analyses (the chosen quantile, or the elbow when 'elbow (top-k)' "
                "is selected). The remaining lines are comparisons: if the cutoffs agree, the hub set is "
                "robust to how it is defined.",
    },
    "rq2_composition": {
        "method": "Per-checkpoint fraction of hub members of each component type (attn q/k/v/z, mlp, "
                  "embed, logit), shown as a single stacked figure with one thin row per task × model size.",
        "how": "Hub members are mapped to their component type via the inventory and counted at each step. "
               "Every row shares one training axis spanning the full step range (labels are row titles on "
               "the side, not between the plots); the order toggle chooses whether task or model size "
               "varies slowly down the stack. Under a quantile definition a row can start late when the "
               "upper tail is empty early in training — switch to 'elbow (top-k)', which is never empty "
               "while components exist, to make every row span all of training.",
        "read": "A band that grows means that component type takes over the hubs during training; stable "
                "bands mean a fixed division of roles. Reading down the aligned rows shows how the "
                "composition shifts across sizes (or tasks) at the same training step.",
    },
    "rq2_composition_cc": {
        "method": "Prewhitened cross-correlation of each hub component-type fraction (the shares in the "
                  "composition panel above — attn q/k/v/z, mlp, embed, logit) against the behavioral "
                  "score, across lags of ±L checkpoints, for every task and model size. A heatmap-coloured "
                  "table gives the lag-0 correlation per (task, size, type); the per-task heatmaps below "
                  "show the full lead-lag profile, rows grouped by model size then component type.",
        "how": "The composition fractions are first-differenced to strip the shared training trend, then correlated with the differenced score at "
               "each lag — the same lead-lag machinery as the turnover and RQ1 analyses. Because the "
               "fractions sum to 1 at every step, a type's rise is mechanically another's fall, so read "
               "the signs as relative shifts in the hub mix, not as independent effects.",
        "read": "A positive lag means the hubs shifting toward that component type leads performance "
                "change; a negative lag means it follows. In the table (blue positive, red negative), "
                "bold and a star mark |correlation| beyond that setting's ±1.96/√n_eff band, and the "
                "(x/tot · +p −n) in the header counts the settings where that type is significant, split by "
                "sign; “×” = that "
                "type's share is constant in the setting (undefined, not 0), “—” = constant behavioral "
                "score, shaded = no data. The last column group is the adjusted R² of the joint "
                "regression on every type's share (the equations below the table). A warm lag-0 cell for, say, mlp means checkpoints where the hubs tilt "
                "toward MLPs coincide with performance gains. Switch the hub-set definition (quantile vs "
                "elbow) to check the pattern is not an artefact of the cut.",
    },
    "rq2_composition_equations": {
        "method": "One joint regression per (task, model size): Δ behavioral score = Σ β · Δ share of each "
                  "hub component type (attn q/k/v/z, mlp, embed, logit), first-differenced and z-scored "
                  "(standardized β), with the RQ1 handling of constant and aliased predictors.",
        "how": "The shares sum to 1 at every checkpoint, so one of them is always a linear combination "
               "of the others: the fit drops it as aliased (named in the equation's tooltip) and every "
               "remaining β reads as a shift of the hubs toward that type at the expense of the "
               "left-out one.",
        "read": "Each component type keeps one colour across equations; terms with |t| ≤ 2 are greyed "
                "out. Which type is left out depends on the setting, so compare signs within a task's "
                "rows rather than raw magnitudes across tasks. Hover a term for β and t.",
    },
    "rq2_overlap": {
        "method": "Jaccard overlap of hub sets for every task pair at each checkpoint (one model size), "
                  "as a pairs×step heatmap. The table beneath lists each task's hub nodes at the selected "
                  "checkpoint.",
        "how": "For each step we intersect each pair of tasks' hub sets; identical hubs give 1, disjoint "
               "give 0. A per-checkpoint square matrix would need one grid per step, so pairs are laid "
               "out as rows and training steps as columns instead.",
        "read": "Warm cells are task pairs that share hubs at that step (general-purpose components); cool "
                "cells indicate task-specific hubs. In the node table, a star marks nodes shared by ≥2 "
                "tasks — these are the cross-task hubs the heatmap is summarising.",
    },
    "rq3_changepoints": {
        "method": "Phase detection on the selected signal for the current setting. Pick the signal and the "
                  "detector: PELT (rbf) splits on distributional shifts, PELT (l2) on mean shifts, "
                  "PELT (rbf, log) pre-logs the signal for multiplicative growth, Binseg cuts an exact "
                  "number of breakpoints k, and HMM labels each step with one of k recurring regimes.",
        "how": "PELT finds the fewest split points that minimize within-segment variability; Binseg takes "
               "exactly k; the HMM instead fits recurring states on the first-differenced signal, so a "
               "late phase can be the same 'kind' as an early one.",
        "read": "Shaded regions are the detected phases and dotted lines are the boundaries. For HMM a "
                "colour reused later means that regime recurred. Switch the detector (k/states slider "
                "feeds Binseg and HMM) to see how robust the phases are to the method.",
    },
    "rq3_grid": {
        "method": "The same phase detector applied to every signal (behavioral score + all graph-level and "
                  "centrality coefficients) across every model size and task — one phase map per task, "
                  "rows grouped by model size then signal, columns the training step.",
        "how": "Each cell's colour is the phase id (change-point segment) or regime (HMM) at that step, so "
               "a colour change along a row is a phase boundary. Rows share the training axis, so "
               "boundaries can be compared across signals and sizes. HMM regime paths are precomputed "
               "offline (they are the one expensive detector), so this reads them instead of refitting; "
               "the change-point detectors run on demand.",
        "read": "Vertically aligned colour changes within a model block are phases shared by performance, "
                "topology and hubs. Reading down the stack shows whether larger models reorganize at the "
                "same training step as smaller ones. Switch detectors to cross-check the boundaries.",
    },
    "rq3_joint": {
        "method": "The same detector, but fit ONCE across all model sizes at once — per task and "
                  "signal — instead of once per model. For each task+signal, every size's trajectory is "
                  "stacked into an (step × size) matrix and a single multivariate segmentation (PELT / "
                  "Binseg) or Gaussian HMM is fit, giving one consensus set of boundaries/regimes. One "
                  "phase map per task, rows = signal (model-free), columns the training step.",
        "how": "Sizes are aligned on the steps common to all of them (the intersection, so coverage is "
               "bounded by the shortest run — the subtitle reports how many sizes and common steps, and "
               "any longer runs that were truncated). Each size's column is z-scored so differing scales "
               "contribute equally, and the change-point penalty is scaled by the number of sizes so the "
               "fit neither under- nor over-segments as dimensions grow. The k/states slider feeds Binseg "
               "and the HMM exactly as above.",
        "read": "A colour change along a row is a boundary the sizes transition through *together*. "
                "Contrast this with the per-model map above: where the joint fit shows one clean boundary "
                "but the per-model rows disagree, the sizes diverge; where both agree, the transition is "
                "genuinely shared across scale.",
    },
    "rq3_regimes": {
        "method": "A Gaussian hidden Markov model (hmmlearn) over the prewhitened series, labeling each "
                  "checkpoint with a recurring regime.",
        "how": "Unlike change points, HMM regimes can recur — a late phase can be the same 'kind' as an "
               "early one — and each step gets a state probability.",
        "read": "The ribbon colour is the most likely regime; lighter shading is lower confidence. Watch "
                "for flicker on noisy series — persistent bands are the meaningful ones.",
    },
}
