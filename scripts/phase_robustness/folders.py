"""Where these scripts read and write: the results folder of the feasibility command, or the one in PHASE_RESULTS."""
import os


def results(main):
    return os.environ.get('PHASE_RESULTS', main + '/artifacts/phases-first-20261229')


def fits(main):
    folder = results(main) + '/choose_fit'
    os.makedirs(folder, exist_ok=True)
    return folder


def robustness(main):
    folder = results(main) + '/robustness'
    os.makedirs(folder, exist_ok=True)
    return folder
