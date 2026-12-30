# Robustness of the phases (Appendix A of the paper)

These scripts produce the numbers of Appendix A. They need the exports in `exports/full` and, for A.2, the saved phases (`cuts.json`, from `python -m nnets_transformer.phases feasibility`).

Run from the repository root. Results go to `choose_fit/` and `robustness/` in `artifacts/phases-first-20261229/`; set `PHASE_RESULTS` to write to another folder, which must then hold `cuts.json` and `settings.csv`.

    export PYTHONPATH=src OMP_NUM_THREADS=1
    PY=.venv-dashboard/bin/python; D=scripts/phase_robustness; M=$PWD

## A.1 Comparing models of a phase

| Command | Check |
|---|---|
| `$PY $D/choose.py $M calibrate 6 150` | Penalties with 5% false positives, from 150 flat curves per group of sizes. Run first: the next two read `prices.json`. |
| `$PY $D/choose.py $M heldout 6` | Held-out loss, absolute error, stable cuts |
| `$PY $D/choose.py $M simulated 6 60` | True and false cuts, with constant and with varying residual variance |
| `$PY $D/decide.py $M` | The selection rule, applied to the held-out loss |
| `$PY $D/fair.py $M` | The comparison under calibrated penalties, with intervals; true and false cuts by model |
| `$PY $D/even.py $M 6` | Uneven phases (after `heldout`) |
| `$PY $D/varying_variance.py $M` | Whether cuts follow a changing residual variance |

## A.2 Recovering the boundaries

| Command | Check |
|---|---|
| `$PY $D/check.py $M method` | Penalty, shortest phase, outliers, time in steps, training length, every other checkpoint, other refits |
| `$PY $D/check.py $M noise` | 20 versions with altered residuals |
| `$PY $D/check.py $M scores` | Task score instead of P(correct) |
| `$PY $D/solid.py $M` | Support for individual boundaries (after `method` and `noise`) |
| `$PY -m nnets_transformer.phases window --phases artifacts/phases-first-20261229 --output artifacts/phases-first-20261229/robustness/tail_check` | Autocorrelation from the last 40 or 80 checkpoints |

`replacements.py` compares P(correct) between activation replacements. The paper does not report it.

## Names

"Noise" in the scripts is the residual variance in the paper, "price" the penalty, "surprise" the held-out loss and "dips" the outliers. The methods are numbered: 1 and 2 levels, 3 and 4 free lines, 5 and 6 connected lines (common, then separate variance), 7 PELT. "6 as it is now" is our procedure with 3 log T, and "7 as in the first dashboard" is PELT with log T.
