#!/usr/bin/env python
"""Verify the integrity of normalized dashboard exports.

For every ``exports/**/manifest.json`` this:
  - recomputes each listed file's SHA-256 and compares it to the hash the exporter
    recorded in ``manifest['files']`` (relpath -> sha256), catching corruption,
    truncation or a partial copy; and
  - sanity-checks the checkpoints table (step range, density / score ranges).

The ``.dashboard-plots-v1-*`` / ``.dashboard-v1-*.json`` folders are a regenerable
plot cache, not data, and are ignored here.

Usage:
    python scripts/verify_exports.py [root]        # root defaults to 'exports'
Exit code is non-zero if any export fails, so it is CI-friendly.
"""
import hashlib
import json
import sys
from pathlib import Path


def file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()  # Python >= 3.11


def check_manifest(manifest_path):
    """Problems with the sha256 of every file the manifest lists (empty list == clean)."""
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files", {})
    problems = [] if files else ["manifest has no 'files' map"]
    for relpath, expected in files.items():
        path = root / relpath
        if not path.exists():
            problems.append(f"missing file: {relpath}")
        elif (got := file_sha256(path)) != expected:
            problems.append(f"sha mismatch: {relpath} (manifest {expected[:12]}…, disk {got[:12]}…)")
    return problems


def sanity_checkpoints(root):
    """Cheap value checks on the checkpoints table — the kind of thing a corrupt row breaks."""
    import pandas as pd
    path = root / "checkpoints.parquet"
    if not path.exists():
        return ["checkpoints.parquet missing"]
    frame = pd.read_parquet(path, columns=["step", "density", "clean_score"])
    out = []
    step = frame["step"]
    if step.min() < 0 or step.max() > 10_000_000:
        out.append(f"step range looks wrong: [{step.min()}, {step.max()}]")
    density = frame["density"].dropna()
    if len(density) and (density.min() < -1e-9 or density.max() > 1 + 1e-6):
        out.append(f"density outside [0, 1]: [{density.min():.3g}, {density.max():.3g}]")
    score = frame["clean_score"].dropna()
    if len(score) and not score.map(lambda v: v == v and abs(v) != float("inf")).all():
        out.append("clean_score has non-finite values")
    return out


def main(root="exports"):
    manifests = sorted(Path(root).rglob("manifest.json"))
    if not manifests:
        print(f"no manifest.json under {root!r}")
        return 1
    failed = 0
    for manifest_path in manifests:
        name = str(manifest_path.parent.relative_to(root))
        problems = check_manifest(manifest_path) + sanity_checkpoints(manifest_path.parent)
        if problems:
            failed += 1
            print(f"FAIL  {name}")
            for problem in problems:
                print(f"       - {problem}")
        else:
            print(f"ok    {name}")
    print(f"\n{len(manifests) - failed}/{len(manifests)} exports verified; {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "exports"))
