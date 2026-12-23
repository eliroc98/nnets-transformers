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
                  "threshold and ablation — one row per task, columns grouped by coefficient type and "
                  "then model size, with adjusted R² at the right.",
        "how": "Prewhitening removes the shared training trend so a coefficient reflects genuine "
               "co-movement rather than both quantities rising over time. The 'first difference' option "
               "subtracts each step from the next; 'AR(1) residual' instead removes each series' own "
               "one-step-lag component (the residual of regressing xₜ on xₜ₋₁), stripping autocorrelation "
               "as well as a linear trend; 'raw levels' applies no prewhitening, correlating the original "
               "non-stationary series (shows overall association but is confounded by the training trend, "
               "so coefficients are usually inflated). Standardizing X makes coefficients comparable.",
        "read": "Each cell is a standardized coefficient, colour-mapped as a heatmap (blue negative, red "
                "positive); bold and a star mark |t| > 2 (roughly significant). Adjusted R² is the joint "
                "share of behavioral change the topology explains. Topology metrics are collinear "
                "(edges/density/active-nodes, and a metric's mean and median, move together), so trust the "
                "joint R² and the sign more than any single cell. Scroll horizontally for more sizes.",
    },
    "rq1_crosscorr": {
        "method": "Prewhitened cross-correlation of each topology metric (graph-level features plus each "
                  "centrality metric's mean and median) against the behavioral score across lags of ±L "
                  "checkpoints. One heatmap per task shows every model size, with rows grouped by model "
                  "and then metric.",
        "how": "After removing the trend, we correlate the two series at each lag. A peak away from lag 0 "
               "means one series systematically leads the other. 'First difference', 'AR(1) residual' and "
               "'raw levels' control the prewhitening exactly as in the regression above.",
        "read": "A star marks |correlation| beyond that setting's ±1.96/√n_eff noise band (n_eff is "
                "reduced for autocorrelated series, and differs by model so the band is per row). A "
                "positive lag means the topology metric leads the behavioral score; a negative lag means "
                "it follows.",
    },
    "rq1_pairs": {
        "method": "Prewhitened cross-correlation of each topology metric (graph-level features plus each "
                  "centrality metric's mean and median) between the selected setting and its siblings — "
                  "the other tasks at this model size, or the other sizes on this task. Siblings are "
                  "deduplicated to the most recent export per model, so a regenerated model is not listed "
                  "twice.",
        "how": "If a metric evolves the same way in both settings, their prewhitened trajectories "
               "correlate; if the network organizes differently, they do not.",
        "read": "Warm cells with a star are settings whose structural evolution matches; near-zero cells "
                "indicate different organizational strategies. Rows span every metric, so centrality "
                "metrics can agree across settings even when raw graph size does not.",
    },
    "rq2_turnover": {
        "method": "Hub turnover (churn = 1 − Jaccard between consecutive upper-tail sets) plotted against "
                  "the behavioral score, with their prewhitened cross-correlation.",
        "how": "Churn measures how much the hub set is reshuffled between checkpoints; we test whether "
               "that reshuffling co-moves with performance change.",
        "read": "High churn = the hubs are being replaced; a significant lag-0 or lead-lag correlation "
                "links hub reorganization to performance change.",
    },
    "rq2_scree": {
        "method": "Sorted centrality values at the selected checkpoint (a scree curve), with the quantile "
                  "cut, a fixed-k cut, and an automatic elbow all marked.",
        "how": "The elbow is the point of maximum distance from the straight line joining the first and "
               "last sorted values — a parameter-free hub-size suggestion.",
        "read": "Compare the three cutoffs: if the quantile, fixed-k and elbow agree, the hub set is "
                "robust to how it is defined. The auto-elbow k is annotated on the curve.",
    },
    "rq2_composition": {
        "method": "Per-checkpoint fraction of hub members of each component type (attn q/k/v/z, mlp, "
                  "embed, logit).",
        "how": "Hub members are mapped to their component type via the inventory and counted at each step.",
        "read": "A band that grows means that component type takes over the hubs during training; stable "
                "bands mean a fixed division of roles.",
    },
    "rq2_overlap": {
        "method": "Jaccard overlap of hub sets between task pairs at each checkpoint (same model size).",
        "how": "For each step we intersect the two tasks' hub sets; identical hubs give 1, disjoint give 0.",
        "read": "High lines are hubs shared across tasks (general-purpose components); low lines indicate "
                "task-specific hubs.",
    },
    "rq3_changepoints": {
        "method": "Change-point detection (ruptures, PELT) on the selected prewhitened trajectory, which "
                  "splits training into phases.",
        "how": "PELT finds the fewest split points that minimize within-segment variability; pre-logging "
               "keeps exponential growth from being chopped into false linear phases.",
        "read": "Shaded regions are the detected phases and vertical lines are the boundaries. Compare the "
                "strips across signals: boundaries that line up vertically are phases shared by "
                "performance, topology and hubs.",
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
