#!/bin/zsh
# From phases-first-20261229/run_configurations.sh and run_networks.sh: random networks, now measured over active vertices, with output in this folder and without zero replacement and matched donors.
# The three configurations are also measured over all vertices, to compare with the saved files. usage, from the code worktree: run_networks.sh MAIN [WORKERS]. Finished files are kept.
M=$1; W=${2:-3}; N=$M/artifacts/active-vertices-20261230; P=$M/.venv-dashboard/bin/python; export OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src
C=("mean/noising/global-valid-position-mean-v1 0.85 global-mean_0.85" "mean/noising/position-aligned-example-mean-v1 0.95 position-mean_0.95" "donor/noising/resample 0.95 resampled-donor_0.95")
# main configuration the first of the ranking with the corrected hub rule (user, 31 December 2026): global mean .50, checks position mean .95 and resampled donor .90. The control over all vertices keeps the three configurations of the saved results.
NEWC=("mean/noising/global-valid-position-mean-v1 0.50 global-mean_0.50" "mean/noising/position-aligned-example-mean-v1 0.95 position-mean_0.95" "donor/noising/resample 0.90 resampled-donor_0.90")
for v in active all; do D=($C); [ $v = active ] && D=($NEWC); for c in $D; do r=${c%% *}; n=${c##* }; t=${${c% *}#* }; f=$N/configurations/$n; [ $v = all ] && f=$N/check_all/configurations/$n; mkdir -p $f
  [ -f $f/graph_chance.parquet ] && continue
  $P -m nnets_transformer.phases chance --exports $M/exports/full --output $f/graph_chance.tmp --replacement $r --thresholds $t --draws 10 --workers $W --vertices $v --log-root $N/logs > $f/chance.txt 2>&1 && mv $f/graph_chance.tmp $f/graph_chance.parquet && echo "$(date +%T) chance $v $n" || echo "FAILED chance $v $n"
done; done
mkdir -p $N/networks
for r in mean/noising/global-valid-position-mean-v1 mean/noising/position-aligned-example-mean-v1 donor/noising/resample; do
  f=$N/networks/${r//\//_}; [ -f $f.parquet ] && continue
  $P -m nnets_transformer.phases chance --exports $M/exports/full --output $f.tmp --replacement $r --thresholds $(seq 0 .05 1) --draws 5 --workers $W --vertices active --log-root $N/logs > $f.txt 2>&1 && mv $f.tmp $f.parquet && echo "$(date +%T) done $r" || echo "$(date +%T) FAILED $r"
done; echo finished
