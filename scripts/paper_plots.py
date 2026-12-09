"""CPU paper-style PDFs from checksum-verified normalized exports.

One nine-page PDF per compatible trajectory. No historical phase boundaries,
smoothing, head diagnostics or functional labels are inferred from graph roles.
"""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

from nnets_transformer.observability import Job, Interrupted, atomic_json


METRICS = ["in_strength", "out_strength", "betweenness", "closeness_in"]


def plot_manifest(path):
    """Verify a completed PDF/preview pair before reusing expensive rendering."""
    manifest = json.loads(Path(path).read_text())
    if len(manifest["pages"]) != 9 or not {"paper-plots.pdf", "topology.png"} <= set(manifest["files"]):
        raise ValueError(f"Incomplete plot report: {path}")
    for name, sha in manifest["files"].items():
        if Path(name).name != name or hashlib.sha256((Path(path).parent/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Plot checksum mismatch: {path}: {name}")
    return manifest


def write_index(output):
    import html
    links = []
    thresholds = set()
    for path in sorted(Path(output).rglob("manifest.json")):
        m = plot_manifest(path)
        thresholds.add(m["threshold"])
        relative = path.parent.relative_to(output)
        title = f"{m['model']} | {m['task']} | {m['replacement_condition']} | steps {min(m['steps'])}–{max(m['steps'])}"
        links.append(f'<li>{html.escape(title)}: <a href="{relative}/paper-plots.pdf">PDF (9 pages)</a> · '
                     f'<a href="{relative}/topology.png">topology preview</a></li>')
    Path(output, "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Fresh paper plots</title>'
        '<h1>Completed fresh sweeps</h1><p>Corrected influence-v2 graphs. Main thresholds: '
        + ", ".join(str(t) for t in sorted(thresholds)) + '; topology shows all '
        'saved thresholds. Distinct tokenizer identities remain separate trajectories; each PDF labels its step range. '
        'Last-set overlap refers to the last observed checkpoint in that trajectory. '
        'No historical phase boundaries. Roles describe structural prominence. '
        'Undefined overlaps appear blank. See each manifest for provenance.</p><ul>' + "\n".join(links) + '</ul>')


def draw_trajectory(repo, export_id, trajectory, output, threshold):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np
    from nnets_transformer.analysis.longitudinal import checkpoint_similarity

    summary = repo.select(export_id, "checkpoints", trajectory).sort_values("step")
    main = summary[summary.threshold == threshold]
    if main.empty:
        raise ValueError(f"Missing threshold {threshold}")
    if set(main.measurement_status) != {"complete"}:
        raise ValueError("Paper reports require fully measured graphs")
    first = main.iloc[0]
    title = f"{first.model_id} | {first.task} | {first.replacement_condition}"
    subtitle = (f"influence-v2; component scope; similarity < {threshold}; {len(main)} checkpoints; "
                f"steps {int(main.step.min())}–{int(main.step.max())}")
    components = repo.select(export_id, "components", trajectory, threshold=threshold)
    roles = repo.select(export_id, "roles", trajectory, threshold=threshold)
    steps = sorted(main.step.unique())
    ticks = np.unique(np.linspace(0, len(steps)-1, 7).astype(int))
    layer_map = components.drop_duplicates("component").set_index("component").layer.to_dict()
    order = list(layer_map)
    output.mkdir(parents=True, exist_ok=False)
    pages = []
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.grid": True,
                         "grid.alpha": .2, "figure.dpi": 120})

    def indexed(ax):
        ax.set_xticks(ticks, [str(steps[t]) for t in ticks], rotation=30)
        ax.set_xlabel("Training step (checkpoint-spaced columns)")

    def progression(ax):
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("Training step (symlog; includes initialization)")

    with PdfPages(output / "paper-plots.pdf") as pdf:
        def save(fig, name):
            pages.append(name)
            fig.suptitle(f"{title}\n{name} — {subtitle}", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, .91))
            pdf.savefig(fig)
            if name == "Topology evolution":
                fig.savefig(output / "topology.png", dpi=150)
            plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, metric in zip(axes.flat, ["active_nodes", "num_edges", "density", "clean_score"]):
            for tau, group in summary.groupby("threshold"):
                # Clean behavior is independent of the graph threshold.
                if metric == "clean_score" and tau != threshold:
                    continue
                ax.plot(group.step, group[metric], marker="." if len(group) == 1 else None, label=f"τ={tau}")
            ax.set_ylabel(metric if metric != "clean_score" else "Clean score (task-specific units)")
            progression(ax)
            ax.legend()
        save(fig, "Topology evolution")

        milestone_steps = [steps[i] for i in np.unique(np.linspace(0, len(steps)-1, 4).astype(int))]
        edges = repo.select(export_id, "edges", trajectory, threshold=threshold)
        for metrics, name in [(["in_strength", "out_strength", "edge_strength"], "Degree and weight distributions"),
                              (["betweenness", "closeness_in"], "Centrality distributions")]:
            fig, axes = plt.subplots(len(metrics), 1, figsize=(11, 8), squeeze=False)
            for ax, metric in zip(axes.flat, metrics):
                for step in milestone_steps:
                    values = (edges.loc[edges.step == step, "strength"] if metric == "edge_strength" else
                              components.loc[(components.step == step) & (components.metric == metric), "value"])
                    values = np.sort(values.dropna().to_numpy())
                    if len(values):
                        ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", label=str(step))
                ax.set_xlabel(metric + (" (strength)" if "strength" in metric else " (dimensionless)"))
                ax.set_ylabel("Empirical CDF (all values)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(title="Training step")
                else:
                    ax.text(.5, .5, "No edges at these checkpoints", ha="center", transform=ax.transAxes)
            save(fig, name)

        fig, axes = plt.subplots(4, 2, figsize=(11, 9))
        for row, metric in enumerate(METRICS):
            frame = roles[roles.metric == metric].sort_values("step")
            for col, field in enumerate(["churn", "final_jaccard"]):
                ax = axes[row, col]
                ax.plot(frame.step, frame[field], marker="." if len(frame) == 1 else None)
                ax.set_ylabel(f"{metric}\n{field}")
                ax.set_ylim(-.05, 1.05)
                progression(ax)
        save(fig, "Role turnover and last-observed-set convergence (undefined overlaps are gaps)")

        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for ax, metric in zip(axes.flat, METRICS):
            _, matrix = checkpoint_similarity(components, metric, .95)
            im = ax.imshow(np.array(matrix, dtype=float), vmin=0, vmax=1, origin="lower", aspect="auto")
            ax.set_title(metric)
            indexed(ax)
            ax.set_yticks(ticks, [str(steps[t]) for t in ticks])
            ax.set_ylabel("Training step")
            fig.colorbar(im, ax=ax, label="Upper-tail Jaccard (blank = undefined)")
        save(fig, "Regime similarity")

        fig, axes = plt.subplots(2, 2, figsize=(11, 10))
        memberships = {}
        for ax, metric in zip(axes.flat, METRICS):
            frame = roles[roles.metric == metric].set_index("step").reindex(steps)
            matrix = np.array([[int(c in set(m)) for m in frame.members] for c in order])
            memberships[metric] = matrix
            ax.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="Blues")
            ax.set_title(metric + " (strictly above 95th percentile)")
            ax.set_yticks(np.arange(len(order)), order, fontsize=3.5)
            indexed(ax)
        save(fig, "Component role lanes and membership heatmaps")

        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        layers = sorted(set(layer_map.values()))
        for ax, metric in zip(axes.flat, METRICS):
            matrix = memberships[metric]
            counts = np.array([matrix[[i for i, c in enumerate(order) if layer_map[c] == layer]].sum(axis=0)
                               for layer in layers], dtype=float)
            total = counts.sum(axis=0)
            shares = np.divide(counts, total, out=np.full_like(counts, np.nan), where=total > 0)
            ax.imshow(shares, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
            ax.set_yticks(range(len(layers)), ["embed" if l < 0 else str(l) for l in layers])
            ax.set_title(metric + " (share; blank = empty upper tail)")
            ax.set_ylabel("Layer")
            indexed(ax)
        save(fig, "Layer occupancy")

        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for ax, metric in zip(axes.flat, METRICS):
            values = components[components.metric == metric].pivot(index="step", columns="component", values="value")
            frequent = np.argsort(-memberships[metric].sum(axis=1), kind="stable")[:5]
            ax.plot(values.index, values.to_numpy(), color=".8", linewidth=.4)
            for idx in frequent:
                c = order[idx]
                ax.plot(values.index, values[c], label=c)
            ax.set_ylabel(metric)
            progression(ax)
            ax.legend(fontsize=5)
        save(fig, "Component traces (five most frequent upper-tail members)")

        fig, ax = plt.subplots(figsize=(11, 10))
        profile = np.column_stack([memberships[m].mean(axis=1) for m in METRICS])
        im = ax.imshow(profile, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        ax.set_yticks(range(len(order)), order, fontsize=5)
        ax.set_xticks(range(4), METRICS)
        fig.colorbar(im, ax=ax, label="Fraction of measured checkpoints in upper tail (not time-weighted)")
        save(fig, "Role profile across all measured checkpoints")
    atomic_json(output / "manifest.json", {
        "trajectory_id": trajectory, "source_manifest_sha256": repo.entry(export_id)["manifest_sha256"],
        "model": first.model_id, "task": first.task, "replacement_condition": first.replacement_condition,
        "threshold": threshold, "graph_version": first.graph_version, "scoring_version": first.scoring_version,
        "steps": [int(s) for s in steps], "pages": pages, "quantile": .95,
        "tie_policy": "strict_above_linear_quantile", "phase_boundaries": None,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}})
    return title


def generate(inputs, output, threshold, job):
    from nnets_transformer.dashboard.repository import Repository
    repo = Repository([inputs])
    if repo.problems or not repo.catalog:
        raise ValueError(f"Invalid or empty export catalog: {repo.problems}")
    count = 0
    for export_id, entry in repo.catalog.items():
        for row in repo.trajectories(export_id).itertuples():
            condition = row.replacement_condition.replace("/", "_")
            relative = Path(entry["name"]) / f"{condition}-{row.trajectory_id[:10]}"
            job.stage("figures", export=entry["name"], condition=row.replacement_condition)
            target = Path(output)/relative
            if (target / "manifest.json").is_file():
                m = plot_manifest(target / "manifest.json")
                if (m["trajectory_id"], m["source_manifest_sha256"], m["threshold"]) != (
                        row.trajectory_id, entry["manifest_sha256"], threshold):
                    raise ValueError(f"Plot source identity changed: {target}")
                job.event("plot_reused", path=str(target))
            else:
                draw_trajectory(repo, export_id, row.trajectory_id, target, threshold)
            count += 1
            job.progress("trajectories", count)
    write_index(output)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=.7)
    args = parser.parse_args()
    with Job("paper-plots") as job:
        generate(args.input, args.output, args.threshold, job)


if __name__ == "__main__":
    try:
        main()
    except Interrupted as exc:
        raise SystemExit(128 + exc.signum)
