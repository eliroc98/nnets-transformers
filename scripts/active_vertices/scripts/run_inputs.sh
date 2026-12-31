#!/bin/zsh
# usage, from the code worktree: run_inputs.sh MAIN [WORKERS]. Finished files are kept.
M=$1; N=$M/artifacts/active-vertices-20261230; export OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src
$M/.venv-dashboard/bin/python -W ignore $N/scripts/inputs.py $M $N/inputs ${2:-4} both >> $N/inputs.txt 2>&1
