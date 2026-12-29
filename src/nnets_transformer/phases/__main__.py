"""python -m nnets_transformer.phases feasibility --exports DIR --output DIR
python -m nnets_transformer.phases serve --exports DIR [--port 8060] [--no-debug]

serve reloads itself, and the open page, whenever a file of this package changes."""
import argparse
from pathlib import Path
import traceback

from nnets_transformer.observability import Job


def page(exports):
    """The dashboard, or a page with the error, so that a mistake in an edited file does not stop the server."""
    try:
        from . import data
        from .app import build
        return build(data.load(exports))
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
    for name in ("feasibility", "serve"):
        command = sub.add_parser(name)
        command.add_argument("--exports", default="exports/full")
        command.add_argument("--log-root", default="logs")
    sub.choices["feasibility"].add_argument("--output", required=True)
    sub.choices["serve"].add_argument("--port", type=int, default=8060)
    sub.choices["serve"].add_argument("--debug", action=argparse.BooleanOptionalAction, default=True,
                                      help="reload on code changes and show errors in the page")
    args = parser.parse_args(argv)
    with Job(f"phases-{args.command}", root=args.log_root, artifact_root=getattr(args, "output", None)) as job:
        if args.command == "serve":
            job.stage("serve")
            files = [str(f) for f in Path(__file__).parent.glob("*.py")]
            page(args.exports).run(host="127.0.0.1", port=args.port, debug=args.debug, extra_files=files if args.debug else None)
            return
        from . import data
        job.stage("load")
        settings = data.load(args.exports)
        job.stage(args.command)
        from .feasibility import tables
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        for name, table in zip(("settings", "phases"), tables(settings)):
            table.to_csv(output / f"{name}.csv", index=False)
            print(f"{len(table)} rows written to {output / f'{name}.csv'}")


if __name__ == "__main__":
    main()
