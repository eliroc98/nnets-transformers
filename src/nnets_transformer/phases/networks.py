"""Which networks the graph pages show: one menu for all of them, and one results folder per choice."""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from dash import Input

NAMES = {"zero_0.85": "Zero replacement, threshold 0.85 (main)", "global-mean_0.85": "Global mean, threshold 0.85",
         "position-mean_0.95": "Position mean, threshold 0.95", "resampled-donor_0.95": "Resampled donor, threshold 0.95"}
MENU = "network"


def available(results):
    """{folder name: label} of the finished configurations, the main one first."""
    return {k: v for k, v in NAMES.items() if (Path(results) / "configurations" / k / "graph_similarity.json").exists()}  # written last


class Chosen:
    """Stands for the results folder of the network chosen in the menu, while a callback runs."""

    def __init__(self, results):
        self.results, self.name = Path(results), ContextVar("network", default=None)

    def __truediv__(self, file):
        name = self.name.get()
        return (self.results / "configurations" / name if name in NAMES else self.results) / file

    def follow(self, app):
        """`app` whose callbacks also run when the menu changes."""
        chosen, inner = self, app

        class Following:
            app = inner

            def callback(self, *where):
                add = inner.callback(*where, Input(MENU, "value"))

                def register(function):
                    @wraps(function)
                    def run(*values):
                        token = chosen.name.set(values[-1])
                        try:
                            return function(*values[:-1])
                        finally:
                            chosen.name.reset(token)
                    return add(run)
                return register
        return Following()


def place(folder):
    return folder if isinstance(folder, Chosen) else Path(folder)


def stamp(path):
    """Changes with the file and with the folder: a key for cached reads."""
    return str(path), path.stat().st_mtime
