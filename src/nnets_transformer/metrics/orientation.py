"""Behavioral-metric orientation — a torch-free lookup.

Analysis and dashboard code must canonicalize scores to "higher is better" without importing
the model stack, so this lives apart from behavioral.py (which imports torch). behavioral.py
re-exports these names for the scoring path.
"""

# Metrics whose raw score is already higher-is-better. Every current task metric qualifies,
# so orientation is presently the identity; this map is the single place to flip a future
# lower-is-better metric so the "higher = better" invariant holds everywhere.
HIGHER_IS_BETTER = {"target_log_probability", "logit_difference", "probability_group_difference"}


def orientation(metric):
    """+1 if higher is better for `metric`, -1 if lower is better."""
    if metric in HIGHER_IS_BETTER:
        return 1.0
    raise ValueError(f"Unknown metric orientation: {metric!r}; add it to HIGHER_IS_BETTER")


def oriented_score(frame, column="clean_score", metric_column="metric", out="oriented_score"):
    """Return a copy of `frame` with a canonical behavioral score oriented so higher is better.

    Reads the per-row `metric` to pick the sign, so mixed-metric frames (across tasks) stay
    consistent. Non-destructive: the original `column` is left untouched.
    """
    result = frame.copy()
    result[out] = frame[column] * frame[metric_column].map(orientation)
    return result
