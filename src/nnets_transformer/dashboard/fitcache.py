"""On-disk cache of the all-settings regression fits, which take minutes to compute.

A file is named by a hash of everything the fits depend on: the exports (their manifests carry the
checksums of every table), the scores and prewhitening methods, and the source of the fitting code.
A change in any of them gives another name, so an outdated file is never read. The files are pickles:
keep the cache directory private to the user running the dashboard.
"""
import hashlib
import json
import os
import pickle
from pathlib import Path

from nnets_transformer.analysis import longitudinal, timeseries
from . import index, repository, rq, state

KEEP = 3  # most recently used files kept; each belongs to one set of exports and one code version


def _code_hash():
    digest = hashlib.sha256()
    for module in (rq, repository, index, state, timeseries, longitudinal):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


CODE_HASH = _code_hash()  # at import: the code this process runs, even if the files are edited later


def fits_path(root, manifests, scores, methods):
    key = json.dumps([CODE_HASH, sorted(manifests), list(scores), list(methods)])
    return Path(root) / f"topology-hub-fits-{hashlib.sha256(key.encode()).hexdigest()[:24]}.pkl"


def load(path):
    """The saved fits, or None when there are none or the file cannot be read."""
    try:
        with open(path, "rb") as handle:
            value = pickle.load(handle)
        os.utime(path)
    except Exception:  # missing, truncated, or written by an incompatible library version: refit
        return None
    return value if isinstance(value, dict) and {"pooled", "fits"} <= set(value) else None


def save(path, value):
    """Write atomically, then drop all but the KEEP most recently used files of this cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    files = sorted(path.parent.glob("topology-hub-fits-*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[KEEP:]:
        old.unlink(missing_ok=True)
