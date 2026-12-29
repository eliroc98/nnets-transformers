"""python -m nnets_transformer.phases feasibility --exports DIR --output DIR
python -m nnets_transformer.phases serve --exports DIR [--port 8060]"""
import argparse
from pathlib import Path

from nnets_transformer.observability import Job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("feasibility", "serve"):
        command = sub.add_parser(name)
        command.add_argument("--exports", default="exports/full")
        command.add_argument("--log-root", default="logs")
    sub.choices["feasibility"].add_argument("--output", required=True)
    sub.choices["serve"].add_argument("--port", type=int, default=8060)
    args = parser.parse_args(argv)
    with Job(f"phases-{args.command}", root=args.log_root, artifact_root=getattr(args, "output", None)) as job:
        from . import data
        job.stage("load")
        settings = data.load(args.exports)
        job.stage(args.command)
        if args.command == "serve":
            from .app import build
            build(settings).run(host="127.0.0.1", port=args.port)
            return
        from .feasibility import table
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        table(settings).to_csv(output / "feasibility.csv", index=False)
        print(f"{len(settings)} settings written to {output / 'feasibility.csv'}")


if __name__ == "__main__":
    main()
