"""Snapshot fully completed model sweeps for a CPU-only local dashboard and plots.

Run after scripts/export_results.py has exported completed models. Never changes
the active run tree, exports, scientific modules or scheduler jobs.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from nnets_transformer.observability import Job, Interrupted, atomic_json


def cpu_requirements(packages):
    """Pin the installed dependency closure for macOS/Python 3.11, without GPU extras."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    pins, pending = {}, list(packages)
    environment = {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix", "extra": ""}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in pins:
            continue
        if name in {"torch", "transformers", "transformer-lens"}:
            raise ValueError(f"Model dependency in CPU bundle: {name}")
        pins[name] = importlib.metadata.version(name)
        for raw in importlib.metadata.requires(name) or []:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate(environment):
                pending.append(requirement.name)
    return "\n".join(f"{name}=={version}" for name, version in sorted(pins.items())) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/full"))
    parser.add_argument("--exports", type=Path, default=Path("exports/full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--reuse-plots", type=Path, help="reuse complete reports with matching source identities/checksums")
    args = parser.parse_args()
    with Job("package-results") as job:
        from nnets_transformer.dashboard.repository import Repository
        root = args.output
        root.mkdir(parents=True, exist_ok=False)
        complete = []
        sweep_manifests = {}
        for manifest in sorted(args.runs.glob("*/sweep.json")):
            sweep = json.loads(manifest.read_text())
            cells = sweep["cells"]
            if cells and all(c["state"] == "completed" for c in cells):
                complete.append(manifest.parent.name)
                sweep_manifests[manifest.parent.name] = sweep
        if not complete:
            raise ValueError("No fully completed model sweeps")
        for model in complete:
            job.stage("snapshot", model=model)
            source = args.exports / model
            # Bundle only what the dashboard loads: the parquet tables, manifests and the hidden
            # per-export index / plot-group dirs. report.html is a standalone static report the app
            # never reads (~5.6 MB each), so it is dropped to keep the bundle minimal. The manifest
            # lists it under "files" (which Repository stats), so drop it there too.
            destination = root / "exports" / model
            shutil.copytree(source, destination, ignore=shutil.ignore_patterns("report.html"))
            for manifest_path in destination.glob("*/manifest.json"):
                manifest = json.loads(manifest_path.read_text())
                if manifest.get("files", {}).pop("report.html", None) is not None:
                    atomic_json(manifest_path, manifest)
            (root / "sweeps" / model).mkdir(parents=True)
            atomic_json(root / "sweeps" / model / "sweep.json", sweep_manifests[model])
        repo = Repository([root / "exports"])
        if repo.problems or len(repo.catalog) != 5 * len(complete):
            raise ValueError(f"Expected five valid task exports per model: {repo.problems}")
        for export_id, entry in repo.catalog.items():
            model = entry["name"].split("/")[0]
            expected_sources = sum(c["state"] == "completed" and c["task"] == entry["name"].split("/")[1]
                                   for c in sweep_manifests[model]["cells"])
            if len(repo.sources(export_id)) != expected_sources:
                raise ValueError(f"Stale export: {entry['name']}; refresh using scripts/export_results.py")
            missing = [t for t in ("trajectory_features", "trajectory_metric_features", "hub_composition")
                       if t not in entry["tables"]]
            if missing:
                raise ValueError(f"{entry['name']} missing RQ feature tables {missing}; run scripts/build_features.py")
            summary = repo.table(export_id, "checkpoints")
            if set(summary.measurement_status) != {"complete"}:
                raise ValueError(f"Incomplete graph measurements: {entry['name']}")
            expected_steps = {int(s.removeprefix("step")) for s in sweep_manifests[model]["checkpoints"]}
            for _, condition in summary.groupby("replacement_condition"):
                for _, graph in condition.groupby("threshold"):
                    if set(graph.step) != expected_steps or len(graph) != len(expected_steps):
                        raise ValueError(f"Missing or duplicate checkpoints: {entry['name']}")
            job.event("export_verified", export=entry["name"], sources=expected_sources,
                      trajectories=len(repo.trajectories(export_id)))
        # Only source/configuration are copied; no environments, models or raw shards.
        shutil.copytree("src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree("configs", root / "configs")
        for name in ["pyproject.toml", "poetry.lock", "README.md"]:
            shutil.copy2(name, root / name)
        (root / "scripts").mkdir()
        for name in ["paper_plots.py", "package_results.py"]:
            shutil.copy2(Path("scripts") / name, root / "scripts" / name)
        packages = ["dash", "dash-cytoscape", "plotly", "pandas", "pyarrow", "numpy", "networkx",
                    "omegaconf", "PyYAML", "matplotlib", "ruptures", "hmmlearn"]
        (root / "requirements-dashboard.txt").write_text(
            "# CPU dashboard/plot dependency closure, installed versions; macOS/Python 3.11 markers.\n"
            + cpu_requirements(packages))
        (root / "start_dashboard.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\n'
            'export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"\n'
            'exec .local-dashboard/bin/python -m nnets_transformer.dashboard serve "$@"\n')
        (root / "start_dashboard.sh").chmod(0o755)
        plots_line = ("Open `plots/index.html` for the nine-page paper-style PDFs and PNG previews "
                      "(no Python or server needed).\n\n" if not args.skip_plots else "")
        (root / "LOCAL-README.md").write_text(
            '# Completed fresh results for macOS\n\n'
            f'Models: {", ".join(complete)}. All 154 checkpoints and compatible task/replacement cells.\n\n'
            'The interactive dashboard includes the research-question tabs (RQ1 Topology, RQ2 Hubs, '
            'RQ3 Phases); their change-point and HMM-regime views need ruptures and hmmlearn, which are '
            'pinned in requirements-dashboard.txt.\n\n'
            + plots_line +
            'To run the dashboard locally, install Python 3.11, open Terminal in this extracted folder, then:\n\n'
            '```bash\npython3.11 -m venv .local-dashboard\n'
            '.local-dashboard/bin/python -m pip install -r requirements-dashboard.txt\n'
            './start_dashboard.sh\n```\n\n'
            'Visit http://127.0.0.1:8050/. Stop with Ctrl+C. No cluster modules, GPU, weights or raw runs are needed. '
            'The CPU dependency pins were tested on the cluster; macOS installation itself has not been tested. '
            'The full experiment Poetry files are retained for provenance, but the local dashboard uses the smaller requirements file. '
            'Local dashboard attempts are logged under `logs/dashboard/`. Remote log paths in source manifests are provenance; '
            'live cluster logs are not bundled. Internet is needed only for initial dependency installation.\n\n'
            'To regenerate the PDFs on macOS to a new location:\n\n'
            '```bash\nPYTHONPATH=src .local-dashboard/bin/python scripts/paper_plots.py --input exports --output plots-new\n```\n\n'
            'Plots use corrected influence-v2 graphs and saved full-graph metrics. Topology shows all four saved thresholds; '
            'other pages use similarity < 0.7 and strict >95th percentile roles. Membership columns are checkpoint-spaced; '
            'line plots use a symlog training-step axis including step0. Role profiles weight checkpoints equally. '
            'Distinct recorded tokenizer identities remain separate trajectories; some final step143000 checkpoints '
            'therefore have separate reports. Final-set overlap refers to the last checkpoint within each compatible trajectory. '
            'No historical phase boundaries are inherited. Undefined overlaps remain blank; empty graphs retain isolated inventory nodes. '
            'Distributions show empirical CDFs at four explicitly labeled checkpoints, including initialization and the final checkpoint. '
            'Strengths are weighted degrees. This is a fresh rendering of the figure families from archived code at 850411f; '
            'the paper source itself is absent from this cluster checkout.\n\n'
            'BUNDLE-MANIFEST.json records SHA256 hashes and run identities. Source/export manifests retain model/tokenizer revisions, '
            'data/scoring identities and original attempt references. Raw activation records and per-example behavior are in the cluster runs; '
            'the bundle contains normalized graphs, metrics, role tables and per-intervention behavioral summaries.\n')
        if args.reuse_plots:
            from paper_plots import plot_manifest, write_index
            expected = {(r.trajectory_id, entry["manifest_sha256"])
                        for eid, entry in repo.catalog.items() for r in repo.trajectories(eid).itertuples()}
            found = []
            for path in args.reuse_plots.rglob("manifest.json"):
                m = plot_manifest(path)
                if m["threshold"] != .7:
                    raise ValueError(f"Unexpected plot threshold: {path}")
                found.append((m["trajectory_id"], m["source_manifest_sha256"]))
            if len(found) != len(expected) or set(found) != expected:
                raise ValueError("Reusable plots must cover exactly the bundled trajectories and source manifests")
            shutil.copytree(args.reuse_plots, root / "plots")
            write_index(root / "plots")
        elif not args.skip_plots:
            from paper_plots import generate
            generate(root / "exports", root / "plots", .7, job)
        # Exercise the actual app against the relocated snapshot, before archiving.
        from nnets_transformer.dashboard.app import create_app
        app = create_app(repo, {"artifact_roots": [str(root / "exports")], "log_root": str(root / "logs")}, job)
        client = app.server.test_client()
        for url in ["/", "/_dash-layout", "/_dash-dependencies"]:
            response = client.get(url)
            if response.status_code != 200:
                raise ValueError(f"Dashboard validation failed: {url}: {response.status_code}")
        # Exercise an RQ path so a missing ruptures/hmmlearn or feature table fails at package time,
        # not when the recipient first opens the Phases tab on their PC.
        from nnets_transformer.dashboard import rq
        sample = next(iter(repo.catalog))
        trajectory = repo.trajectories(sample).trajectory_id.iloc[0]
        present = repo.thresholds(sample, trajectory)
        rq_threshold = .7 if .7 in present else present[-1]
        rq_metric = repo.metrics(sample, trajectory)[0]
        if rq.phases(repo, sample, trajectory, rq_threshold, rq_metric, "behavioral score") is None:
            raise ValueError("RQ phase computation returned no data for the bundled exports")
        if any(name in sys.modules for name in ["torch", "transformers", "transformer_lens"]):
            raise AssertionError("Packaging/dashboard imported model libraries")
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
        atomic_json(root / "BUNDLE-MANIFEST.json", {
            "created": datetime.now().astimezone().isoformat(), "models": complete, "exports": len(repo.catalog),
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "files": files, "validation": "export SHA256, source counts, complete graphs, Dash HTTP/layout/dependencies, no model imports",
            "log_directory": str(job.directory)})
        archive = root.with_suffix(".tar.gz")
        if archive.exists():
            raise FileExistsError(archive)
        job.stage("archive", path=str(archive))
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname=root.name, filter=lambda info: None if "__pycache__" in Path(info.name).parts else info)
        # Read every member back through gzip CRC validation and verify file hashes.
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if member.isfile():
                    relative = str(Path(member.name).relative_to(root.name))
                    if relative in files:
                        digest = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                        if digest != files[relative]:
                            raise ValueError(f"Archive checksum mismatch: {relative}")
        checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.with_suffix(archive.suffix + ".sha256").write_text(f"{checksum}  {archive.name}\n")
        job.artifact(archive)
        print(f"Bundle ready: {archive} ({archive.stat().st_size/1024**2:.1f} MiB)")
        if (root / "plots").is_dir():
            plots_archive = root.parent / (root.name + "-plots.tar.gz")
            if plots_archive.exists():
                raise FileExistsError(plots_archive)
            with tarfile.open(plots_archive, "w:gz") as tar:
                for name in ["plots", "LOCAL-README.md", "BUNDLE-MANIFEST.json"]:
                    tar.add(root / name, arcname=f"{root.name}/{name}")
            with tarfile.open(plots_archive, "r:gz") as tar:
                for member in tar:
                    if member.isfile():
                        relative = str(Path(member.name).relative_to(root.name))
                        data = tar.extractfile(member).read()
                        if relative in files and hashlib.sha256(data).hexdigest() != files[relative]:
                            raise ValueError(f"Plot archive checksum mismatch: {relative}")
            sha = hashlib.sha256(plots_archive.read_bytes()).hexdigest()
            plots_archive.with_suffix(plots_archive.suffix + ".sha256").write_text(f"{sha}  {plots_archive.name}\n")
            job.artifact(plots_archive)
            print(f"Plots only: {plots_archive} ({plots_archive.stat().st_size/1024**2:.1f} MiB)")


if __name__ == "__main__":
    try:
        main()
    except Interrupted as exc:
        raise SystemExit(128 + exc.signum)
