#!/bin/zsh
# Step 3: choice of the configuration under the new rule (networks/) and the old one (networks_old_rule/). usage, from the code worktree: run_choice.sh MAIN active|all [WORKERS per job]
M=$1; R=$M/artifacts/active-vertices-20261230; [ $2 = all ] && R=$R/check_all; P=$M/.venv-dashboard/bin/python; W=${3:-3}; export OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src
for d in networks networks_old_rule; do cd $R/$d; for t in "" task; do ( $P -W ignore radar.py $M $W $t > radar${t:+_task_score}.txt 2>&1 && $P -W ignore choose.py $t nozero > choose${t:+_task_score}_nozero.txt 2>&1 && echo "done $d ${t:-P(correct)}" || echo "FAILED $d $t" ) & done; wait; done
