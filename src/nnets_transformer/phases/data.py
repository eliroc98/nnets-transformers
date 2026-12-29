"""Score and graph size of every setting in one fixed configuration."""
import numpy as np
import pandas as pd

from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository

REPLACEMENT = "mean/noising/global-valid-position-mean-v1"
THRESHOLD = .9
SCORE = "normp"  # P(correct)


def load(exports, replacement=REPLACEMENT, threshold=THRESHOLD, score=SCORE):
    """[{task, model, frame}] with one row per checkpoint: step, score, num_edges, num_nodes (all possible nodes). Degraded 12B steps are left out."""
    repository, out = Repository([str(exports)]), []
    read = lambda export_id, trajectory: rq._features(repository, export_id, trajectory, threshold, score)
    for row, _, table in rq._each_setting(repository, replacement, read):
        if table.empty:
            continue
        frame = pd.DataFrame(dict(step=table.step.to_numpy(int), score=table.oriented_clean_score.to_numpy(float),
                                  num_edges=table.num_edges.to_numpy(float), num_nodes=table.num_nodes.to_numpy(float)))
        out.append(dict(task=row.task, model=row.model.split("/")[-1],
                        frame=frame[np.isfinite(frame.score)].reset_index(drop=True)))
    return sorted(out, key=lambda s: (rq.task_key(s["task"]), rq.model_size_key(s["model"])))
