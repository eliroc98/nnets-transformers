#!/bin/zsh
# Steps 4 to 10. usage, from the code worktree: run_steps.sh MAIN active|all graph|analyse|hubs|figures
M=$1; v=$2; N=$M/artifacts/active-vertices-20261230; R=$N; [ $v = all ] && R=$N/check_all; P=($M/.venv-dashboard/bin/python -W ignore); export OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src; mkdir -p $R/figures; F=$R/figures
C=("mean/noising/global-valid-position-mean-v1 0.85 global-mean_0.85" "mean/noising/position-aligned-example-mean-v1 0.95 position-mean_0.95" "donor/noising/resample 0.95 resampled-donor_0.95")
NEWC=("mean/noising/global-valid-position-mean-v1 0.50 global-mean_0.50" "mean/noising/position-aligned-example-mean-v1 0.95 position-mean_0.95" "donor/noising/resample 0.90 resampled-donor_0.90"); G=(); MAINC=global-mean_0.85; I=$v; [ $v = active ] && I=active_positive
# the control over all vertices keeps the configurations of the saved results; resampled donor .95 over active vertices is only for the comparisons at one shared threshold (same_threshold.py, tab:prompts)
[ $v = active ] && C=($NEWC) && MAINC=global-mean_0.50 && G=("donor/noising/resample 0.95 resampled-donor_0.95" "mean/noising/global-valid-position-mean-v1 0.65 global-mean_0.65")  # global mean .65 only to separate the threshold from the hub rule
run() { local o=$1; shift; "$@" > $o 2>&1 && echo "ok ${o#$R/}" || echo "FAILED ${o#$R/}"; }
case $3 in
graph) for c in $C $G; do r=${c%% *}; n=${c##* }; t=${${c% *}#* }; run $R/configurations/$n/graph.txt $P -m nnets_transformer.phases graph --exports $M/exports/full --phases $R --output $R/configurations/$n --replacement $r --threshold $t --vertices $v --inputs $N/inputs/$I --log-root $N/logs & done; wait
  [ $v = active ] && for c in $C $G; do r=${c%% *}; n=${c##* }; t=${${c% *}#* }; run $R/configurations/$n/betweenness_hubs.txt $P $N/scripts/betweenness_hubs.py $R $n $r $t & done; wait
  run $R/configurations/same_threshold.txt $P $R/configurations/same_threshold.py $M
  $P -c "import pandas as pd;pd.read_parquet('$R/configurations/$MAINC/graph_phases.parquet',columns=['task','model','phase','kind']).to_parquet('$R/graph_phases.parquet',index=False)";;
analyse) run $R/configurations/compare.txt $P $R/configurations/compare.py $M & run $R/configurations/lead.txt $P $R/configurations/lead.py $R &
  for c in $C; do n=${c##* }; run $R/configurations/lead_ar1_$n.txt $P $R/configurations/lead_ar1.py $R $n & done
  run $R/paper_figures/rq3_numbers.txt $P $R/paper_figures/rq3_numbers.py $R & run $R/replacement_check/step1.txt $P $R/replacement_check/step1.py $R $R/replacement_check/prompts.csv & run $R/replacement_check/permutation.txt $P $R/replacement_check/permutation.py $R & wait;;
hubs) Q=("" 95th); [ "$4" = elbow ] && Q=(""); [ "$4" = 95th ] && Q=(95th)  # fourth argument: only one of the two hub rules
  for q in "${Q[@]}"; do for c in $C; do n=${c##* }; s=_elbow; [ "$q" ] && s=; [ -f $R/hubs/${n}${s}_tasks.parquet ] || run $R/hubs/${n}${s}_run.txt $P $R/hubs/run.py $M $n ${c%% *} ${${c% *}#* } $q || true; done; done;;
matrices) for c in $C; do n=${c##* }; run $R/hubs/${n}_matrices.txt $P $R/hubs/matrices.py $M $n ${c%% *} ${${c% *}#* }; [ $v = all ] && break; done;;
summaries) for c in $C; do n=${c##* }; for s in _elbow ""; do run $R/hubs/$n$s.txt $P $R/hubs/summary.py $R $n$s & done; done; run $R/hubs/table.txt $P $R/hubs/table.py $R & run $R/hubs/component_types.txt $P $R/hubs/component_types.py $R & run $R/extra.txt $P $N/scripts/extra.py $M $R & wait;;
position) run $R/hubs/position.txt $P $R/hubs/position.py $M;;
figures) D=$R/paper_figures; run $D/rq3.txt $P $D/rq3.py $R $F & run $D/network_example.txt $P $D/network_example.py $R $F/network_example.pdf & run $D/paths.txt $P $D/paths.py $R $F &
  [ $v = active ] && run $D/network_lead.txt $P $D/network_lead.py $R $F &
  run $D/hub_types.txt $P $D/hub_types.py $R $F & run $D/hub_matrices.txt $P $D/hub_matrices.py $R $F & run $D/phase_control.txt $P $N/scripts/phase_control.py $R ${M:h:h}/paper/images/phase-control.tex $F/phase-control.tex & [ $v = active ] && run $D/intro_lens.txt $P $D/intro_lens.py $M/exports/full $R $F/intro_lens.pdf &
  wait; for e in pdf png; do mv $F/paths.$e $F/training_paths.$e; done;;
esac; echo finished
