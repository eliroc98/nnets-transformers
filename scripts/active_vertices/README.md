# Networks over active vertices

These scripts produce the network results of the paper, computed over the components that have at least one edge (active vertices). They need the exports in `exports/full` and the code in `src/nnets_transformer/phases`.

## Before running

The scripts look for each other and for their data inside the results folder, so copy them there first. They overwrite results with the same name. From the repository root:

```bash
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1
M=$PWD; N=$M/artifacts/active-vertices-20261230; PY=.venv-dashboard/bin/python; S=$N/scripts
rsync -a scripts/active_vertices/ $N/
```

The folder must also hold `cuts.json`, `settings.csv` and `robustness/` from `artifacts/phases-first-20261229/`: training phases depend only on performance and do not change. From the same folder, copy `replacement_check/prompts.csv` (prompt variation) and `networks/cuts_task_score.json` (phases from the task score; also to `networks_old_rule/`).

The scripts are written for zsh and for three to four processes at a time.

## Main analysis, in order

| Command | Result |
|---|---|
| `zsh $S/run_inputs.sh $M` | Measures of every network over active vertices |
| `$PY $S/hub_inputs.py $M $N/inputs/active_positive 3` | Hub measures with the rule that a hub needs a positive centrality |
| `zsh $S/run_networks.sh $M 3` | Random networks |
| `$PY $S/rank_series.py $M $N/networks active 3` | Ranking of the configurations |
| `zsh $S/run_choice.sh $M active 3` | Common changes that reverse between configurations |
| `zsh $S/run_steps.sh $M active graph` | Comparison of phases for each configuration |
| `zsh $S/run_steps.sh $M active analyse` | Changes, timing, prompt variation |
| `zsh $S/run_steps.sh $M active hubs` | Identity of hubs, with both hub rules (`elbow` or `95th` as fourth argument for one) |
| `zsh $S/run_steps.sh $M active matrices` | Overlap of hubs between all checkpoints |
| `zsh $S/run_steps.sh $M active position` | Overlap of hubs with depth kept |
| `zsh $S/run_steps.sh $M active summaries` | Hub numbers quoted in the text |
| `zsh $S/run_steps.sh $M active figures` | Figures |
| `$PY $N/networks/network_configurations.py $N/networks $N/figures/network_configurations` | Figure of the configurations |
| `$PY $S/hub_timing.py $N` | How fast sending and receiving hubs approach the final ones |
| `$PY $S/tables.py $N MAIN_TEX $N/tables OLDER_MAIN_TEX` | Tables in LaTeX, with the layout of `MAIN_TEX` |

`step3/` holds an earlier test of task-specific change that the paper does not use.

## Reports

| Script | Reports |
|---|---|
| `active_sets.py` | How often the set of active vertices changes |
| `betweenness_hubs.py`, `zero_hubs.py`, `empty_hubs.py` | Networks without betweenness hubs |
| `constants.py` | Measures that do not vary |
| `attribution.py` | Effect of the active vertices, the hub rule and the threshold |

`attribution.py` and `hub_timing.py` also read the results at 0.65 with the earlier hub rule (`old_hub_rule/` in the results folder) and those of `artifacts/phases-first-20261229/`.

## Checks

The `verify_*.py` scripts compare the results with separate calculations: measures, hub sets, ranking, lead curve and overlap of hubs. `verify_all.py` and `verify_hubs.py` compare the control over all components with the saved results of the earlier analysis.

## Origin

Most scripts come from `artifacts/phases-first-20261229/`, which Git ignores. `port.py` made the copies and lists every change. It is kept as a record and is not needed to run the analysis.
