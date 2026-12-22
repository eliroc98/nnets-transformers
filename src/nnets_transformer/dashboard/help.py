"""Info-icon copy for the research-question tabs.

Every analysis gets three fixed fields so a reader always sees the method, the intuition, and
how to read the result. Kept in one place so the text is reusable and testable; the callbacks
render HELP_TEXT[key] behind an ⓘ toggle (the pattern the Overview tab already uses).
"""

HELP_TEXT = {
    "rq1_regression": {
        "method": "One multivariate time-series model: y = behavioral score, X = the topology metrics "
                  "from the Overview tab. Both are prewhitened (first difference) and X is z-scored, then "
                  "fit by ordinary least squares.",
        "how": "Prewhitening removes the shared training trend so a coefficient reflects genuine "
               "co-movement rather than both quantities rising over time. Standardizing X makes the "
               "coefficients directly comparable in size.",
        "read": "Each bar is a standardized coefficient; a star marks |t| > 2 (roughly significant). "
                "Adjusted R² is the joint share of behavioral change the topology explains. Topology "
                "metrics are collinear (edges/density/active-nodes move together), so trust the joint R² "
                "and the sign more than any single bar.",
    },
    "rq1_crosscorr": {
        "method": "Prewhitened cross-correlation of each topology metric against the behavioral score "
                  "across lags of ±L checkpoints.",
        "how": "After removing the trend, we correlate the two series at each lag. A peak away from lag 0 "
               "means one series systematically leads the other.",
        "read": "A star marks |correlation| beyond the ±1.96/√n_eff noise band (n_eff is reduced for "
                "autocorrelated series). A positive lag means the topology metric leads the behavioral "
                "score; a negative lag means it follows.",
    },
    "rq1_pairs": {
        "method": "Prewhitened cross-correlation of the same topology metric between two settings "
                  "(two tasks at one model size, or two sizes on one task).",
        "how": "If a metric evolves the same way in both settings, their prewhitened trajectories "
               "correlate; if the network organizes differently, they do not.",
        "read": "Warm cells with a star are settings whose structural evolution matches; near-zero cells "
                "indicate different organizational strategies.",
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
