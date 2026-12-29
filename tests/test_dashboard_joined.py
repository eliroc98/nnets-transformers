"""Checkpoints split only by tokenizer files are read as one trajectory."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

from nnets_transformer.analysis.longitudinal import role_dynamics
from nnets_transformer.dashboard import repository, rq
from nnets_transformer.dashboard.index import build_index
from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.dashboard.state import ViewState, reconcile

EARLY, LATE, OTHER = "early", "late", "other"
STEPS = {EARLY: [0, 1, 2], LATE: [3, 4, 5, 6]}
HUBS = {0: "a", 1: "a", 2: "b", 3: "c", 4: "c", 5: "a", 6: "a"}


def _export(root, late_evaluation="same", steps=STEPS):
    directory = Path(root) / "full" / "pythia-2.8b" / "ioi"
    directory.mkdir(parents=True)
    checkpoints, components, roles, features, regimes = [], [], [], [], []
    pieces = [(EARLY, "zero/noising", "same", steps[EARLY]), (LATE, "zero/noising", late_evaluation, steps[LATE]),
              (OTHER, "mean/noising", "same", [0, 1])]
    for tid, condition, evaluation, piece_steps in pieces:
        own = [dict(run_id=tid, trajectory_id=tid, threshold=.7, resolution="component", graph_version="v2",
                    metric="in_strength", step=s, component=c, value=float(c == HUBS[s])) for s in piece_steps for c in "abc"]
        components += own
        dynamics = role_dynamics(pd.DataFrame(own), .5)
        roles.append(dynamics)
        features.append(dynamics.drop(columns=["members", "tie_policy"]).rename(columns={"run_id": "trajectory_id"})
                        .assign(mean=1 / 3, median=0.))
        checkpoints += [dict(trajectory_id=tid, model_id="pythia-2.8b", task="ioi", replacement=condition.split("/")[0],
                             replacement_condition=condition, evaluation_sha256=evaluation, graph_version="v2",
                             resolution="component", threshold=.7, step=s, density=.1 * s,
                             oriented_clean_score=float(s), is_live=True) for s in piece_steps]
        regimes.append(dict(trajectory_id=tid, threshold=.7, signal="density", n_states=3,
                            steps=piece_steps, states=[0] * len(piece_steps)))
    frames = {"checkpoints": pd.DataFrame(checkpoints), "trajectory_features": pd.DataFrame(checkpoints),
              "components": pd.DataFrame(components), "roles": pd.concat(roles, ignore_index=True),
              "trajectory_metric_features": pd.concat(features, ignore_index=True).assign(quantile=.95),
              "hmm_regimes": pd.DataFrame(regimes)}
    frames["roles"]["quantile"] = .95
    files = {}
    for name, frame in frames.items():
        path = directory / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(
        {"schema_version": "normalized-experiment-v1", "state": "completed", "files": files,
         "tables": {n: f"{n}.parquet" for n in frames}, "sources": []}))
    repo = Repository([root])
    return repo, next(iter(repo.catalog))


class JoinedTrajectories(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def test_all_checkpoints_are_read(self):
        repo, eid = _export(self.root)
        for _ in range(2):  # without, then with, the selector index
            table = repo.trajectories(eid).set_index("trajectory_id")
            self.assertEqual(table.checkpoints.to_dict(), {LATE: 7, OTHER: 2})
            self.assertEqual(repo.steps(eid, LATE), list(range(7)))
            rows = repo.select(eid, "checkpoints", LATE, columns=["trajectory_id", "step"])
            self.assertEqual(rows.step.tolist(), list(range(7)))
            self.assertEqual(set(rows.trajectory_id), {LATE})
            build_index(repo, eid)
            repo.refresh()
        self.assertEqual(set(repo.recorded_trajectories(eid).trajectory_id), {EARLY, LATE, OTHER})

    def test_turnover_crosses_the_join(self):
        repo, eid = _export(self.root)
        for name in ("roles", "trajectory_metric_features"):
            rows = repo.select(eid, name, LATE, threshold=.7, quantile=.95)
            self.assertTrue(pd.isna(rows.churn[0]))
            self.assertEqual(rows.churn[1:].tolist(), [0, 1, 1, 0, 1, 0])  # step 3 compares with step 2
            self.assertEqual(rows.final_jaccard.tolist(), [1, 1, 0, 0, 0, 1, 1])
            self.assertEqual(repo.select(eid, name, LATE, step=3).churn.tolist(), [1])

    def test_churn_at_every_threshold_matches_the_joined_run(self):
        for steps in (STEPS, {EARLY: [0, 2, 5], LATE: [1, 3, 4, 6]}):  # one join, then interleaved pieces
            with tempfile.TemporaryDirectory() as root:
                repo, eid = _export(root, steps=steps)
                table = repo.churn_by_threshold(eid, LATE, .95)
                joined = repo.select(eid, "trajectory_metric_features", LATE, threshold=.7, quantile=.95)
                self.assertEqual(table.step.tolist(), joined.step.tolist())
                self.assertTrue(pd.isna(table.churn[0]))
                self.assertEqual(table.churn[1:].tolist(), joined.churn[1:].tolist())

    def test_phases_use_the_whole_run(self):
        repo, eid = _export(self.root)
        self.assertTrue(repo.select(eid, "hmm_regimes", LATE).empty)
        for method in ("pelt_rbf", "hmm"):
            grid = rq.grid_phases(repo, .7, "zero/noising", method)["per_task"]["ioi"]
            self.assertEqual(grid["steps"], list(range(7)))
            self.assertTrue(all(None not in row["labels"] for row in grid["rows"]))

    def test_saved_views_of_a_piece_open_the_joined_run(self):
        repo, eid = _export(self.root)
        state, notes = reconcile(ViewState(export_id=eid, trajectory_id=EARLY, threshold=.7, metric="in_strength", step=1), repo)
        self.assertEqual((state.trajectory_id, state.step, notes), (LATE, 1, []))

    def test_different_evaluation_data_or_repeated_steps_stay_apart(self):
        for index, options in enumerate(({"late_evaluation": "changed"}, {"late_evaluation": None},
                                         {"steps": {EARLY: [0, 1, 2], LATE: [2, 3, 4]}})):
            repo, eid = _export(Path(self.root) / str(index), **options)
            self.assertEqual(set(repo.trajectories(eid).trajectory_id), {EARLY, LATE, OTHER})


class ExcludedCheckpoints(unittest.TestCase):
    """Checkpoints named in EXCLUDED_STEPS are recorded but never shown or fitted."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        patch = mock.patch.dict(repository.EXCLUDED_STEPS, {"pythia-2.8b": (1, 4)})
        patch.start()
        self.addCleanup(patch.stop)

    def test_left_out_of_every_read(self):
        repo, eid = _export(self.root)
        kept = [0, 2, 3, 5, 6]
        for _ in range(2):  # without, then with, the selector index
            self.assertEqual(repo.steps(eid, LATE), kept)
            self.assertEqual(repo.trajectories(eid).set_index("trajectory_id").checkpoints.to_dict(), {LATE: 5, OTHER: 1})
            for name in ("checkpoints", "components", "roles", "trajectory_features", "trajectory_metric_features"):
                self.assertEqual(sorted(set(repo.select(eid, name, LATE).step)), kept, name)
            self.assertEqual(repo.select(eid, "checkpoints", OTHER).step.tolist(), [0])  # a single piece
            self.assertTrue(repo.select(eid, "hmm_regimes", LATE).empty)
            self.assertTrue(repo.select(eid, "hmm_regimes", OTHER).empty)
            self.assertEqual(sorted(set(repo._pieces_rows(eid, "components", LATE, ["step"]).step)), kept)
            build_index(repo, eid)
            repo.refresh()
        self.assertEqual(sorted(set(repo.table(eid, "checkpoints").step)), list(range(7)))

    def test_churn_compares_with_the_previous_kept_checkpoint(self):
        repo, eid = _export(self.root)
        # Hubs: 0 a, 2 b, 3 c, 5 a, 6 a. Recorded churn at 2 and 5 was against the excluded 1 and 4.
        want = {2: 1.0, 3: 1.0, 5: 1.0, 6: 0.0}
        for rows in (repo.select(eid, "roles", LATE), repo.select(eid, "trajectory_metric_features", LATE),
                     repo.churn_by_threshold(eid, LATE, .95)):
            churn = rows.set_index("step").churn
            self.assertTrue(pd.isna(churn[0]))
            self.assertEqual(churn.drop(0).to_dict(), want)

    def test_first_kept_checkpoint_has_no_churn(self):
        with mock.patch.dict(repository.EXCLUDED_STEPS, {"pythia-2.8b": (0,)}):
            repo, eid = _export(self.root)
            churn = repo.churn_by_threshold(eid, LATE, .95).set_index("step").churn
            self.assertTrue(pd.isna(churn[1]))
            self.assertEqual(churn[2], 1.0)

    def test_other_models_keep_every_checkpoint(self):
        with mock.patch.dict(repository.EXCLUDED_STEPS, {"pythia-12b": (1, 4)}, clear=True):
            repo, eid = _export(self.root)
            self.assertEqual(repo.steps(eid, LATE), list(range(7)))


if __name__ == "__main__":
    unittest.main()
