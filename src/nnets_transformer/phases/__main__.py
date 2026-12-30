"""python -m nnets_transformer.phases feasibility --exports DIR --output DIR
python -m nnets_transformer.phases chance --exports DIR --output DIR [--thresholds .9] [--draws 10] [--vertices active]
python -m nnets_transformer.phases graph --exports DIR --output DIR [--phases DIR] [--replacement mean/noising/...] [--threshold .9] [--vertices active --inputs DIR]
python -m nnets_transformer.phases window --exports DIR --output DIR [--phases DIR] [--windows 40 80]
python -m nnets_transformer.phases serve --exports DIR [--results DIR] [--port 8060] [--no-debug]

serve reloads itself, and the open page, whenever a file of this package changes."""
import argparse
import json
from pathlib import Path
import traceback

from nnets_transformer.analysis.vertices import VERTICES
from nnets_transformer.observability import Job

from . import data


def page(exports, cuts):
    """The dashboard, or a page with the error, so that a mistake in an edited file does not stop the server."""
    try:
        from .app import build
        return build(data.load(exports), cuts, exports)
    except Exception:
        from dash import Dash, html
        message = traceback.format_exc()
        print(message, flush=True)
        app = Dash(__name__, title="Error")
        app.layout = html.Div([html.H1("The code has an error"), html.P("This page reloads when the file is fixed."), html.Pre(message)])
        return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("feasibility", "chance", "graph", "window", "serve"):
        command = sub.add_parser(name)
        command.add_argument("--exports", default="exports/full")
        command.add_argument("--log-root", default="logs")
    sub.choices["feasibility"].add_argument("--output", required=True)
    sub.choices["chance"].add_argument("--output", required=True, help="file to write; the graph command reads graph_chance.parquet")
    sub.choices["chance"].add_argument("--thresholds", type=float, nargs="+", default=[data.THRESHOLD])
    sub.choices["chance"].add_argument("--draws", type=int, default=10)
    sub.choices["chance"].add_argument("--workers", type=int, default=6)
    sub.choices["chance"].add_argument("--replacement", default=data.REPLACEMENT)
    sub.choices["graph"].add_argument("--output", required=True, help="folder to write; must hold graph_chance.parquet for the same networks")
    sub.choices["graph"].add_argument("--phases", help="results folder of the feasibility command, if it is not the output")
    sub.choices["graph"].add_argument("--replacement", default=data.REPLACEMENT)
    sub.choices["graph"].add_argument("--threshold", type=float, default=data.THRESHOLD)
    for name in ("chance", "graph"):
        sub.choices[name].add_argument("--vertices", choices=VERTICES, default="all", help="measure over all components, or only over those with an edge")
    sub.choices["graph"].add_argument("--inputs", help="folder with the metrics by checkpoint over the same vertices")
    sub.choices["window"].add_argument("--output", required=True, help="folder to write")
    sub.choices["window"].add_argument("--phases", help="results folder of the feasibility command, if it is not the output")
    sub.choices["window"].add_argument("--windows", type=int, nargs="+", default=[40, 80], help="numbers of last checkpoints")
    sub.choices["window"].add_argument("--workers", type=int, default=6)
    sub.choices["serve"].add_argument("--port", type=int, default=8060)
    sub.choices["serve"].add_argument("--debug", action=argparse.BooleanOptionalAction, default=True,
                                      help="reload on code changes and show errors in the page")
    sub.choices["serve"].add_argument("--results", help="output folder of the feasibility command")
    args = parser.parse_args(argv)
    with Job(f"phases-{args.command}", root=args.log_root, artifact_root=Path(args.output).parent if args.command == "chance" else getattr(args, "output", None)) as job:
        if args.command == "serve":
            job.stage("serve")
            results = args.results or Path(args.exports).parents[1] / "artifacts/phases-first-20261229"
            cuts = Path(results) / "cuts.json"
            files = [str(f) for f in Path(__file__).parent.glob("*.py")]
            page(args.exports, cuts).run(host="127.0.0.1", port=args.port, debug=args.debug, extra_files=files if args.debug else None)
            return
        job.stage("load")
        settings = data.load(args.exports, args.replacement, args.threshold) if args.command == "graph" else data.load(args.exports)
        job.stage(args.command)
        if args.command == "chance":
            from .chance import results
            rows = results(args.exports, settings, args.thresholds, args.draws, args.workers, replacement=args.replacement, vertices=args.vertices)
            rows.to_parquet(args.output, index=False)
            print(f"{len(rows)} rows written to {args.output}")
            return
        if args.command == "graph":
            from .graph import results
            rows = results(settings, Path(args.exports).parents[1] / "artifacts", args.output, args.phases, args.replacement, args.threshold, args.vertices, args.inputs)
            print(f"{len(rows)} distributions written to {args.output}")
            return
        if args.command == "window":
            from .window import results, summary
            cuts = json.loads((Path(args.phases or args.output) / "cuts.json").read_text())
            tables = results(settings, cuts, args.windows, args.workers)
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            for name, table in zip(("window_settings", "window_boundaries"), tables):
                table.to_csv(output / f"{name}.csv", index=False)
            (output / "window.txt").write_text(summary(*tables) + "\n")
            print(summary(*tables))
            return
        from .feasibility import tables
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        *found, cuts = tables(settings)
        (output / "cuts.json").write_text(json.dumps(cuts))
        for name, table in zip(("settings", "phases"), found):
            table.to_csv(output / f"{name}.csv", index=False)
            print(f"{len(table)} rows written to {output / f'{name}.csv'}")


if __name__ == "__main__":
    main()
