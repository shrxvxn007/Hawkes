"""Run one Hawkes research workflow from the command line."""
import argparse
import logging
from pathlib import Path
import sys
from yaml import YAMLError

from . import experiments
from .config import day_range, load_config
from .data import clean_day
from .report import generate


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="YAML config path")
    common.add_argument("--set", dest="overrides", action="append", default=argparse.SUPPRESS,
                        metavar="KEY=VALUE", help="override a YAML key, including dotted keys")
    common.add_argument("--data-dir", type=Path, default=argparse.SUPPRESS)
    common.add_argument("--results-dir", type=Path, default=argparse.SUPPRESS)

    cli = argparse.ArgumentParser(prog="hawkesbtc", parents=[common])
    sub = cli.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", parents=[common], help="download and verify daily aggTrades")
    download.add_argument("--date", help="single date in YYYY-MM-DD format")
    download.add_argument("--start", help="first date, inclusive")
    download.add_argument("--end", help="last date, inclusive")
    definitions = {
        "pilot": "fit Exp-1 and Poisson on one day and print a verdict",
        "compare": "compare kernels and residual diagnostics",
        "seasonality": "compare constant and leave-one-day-out seasonal baselines",
        "timeseries": "fit one sampled day per month",
        "shocks": "run a price-shock and scheduled-event study",
        "forecast": "evaluate count predictions out of sample at the configured horizon",
        "forecast-short": "evaluate one- through five-second count predictions",
        "robustness": "vary ties, jitter seed, window, history and side",
        "figure-burst": "plot an observed burst and a simulated counterpart",
        "report": "assemble the latest completed runs into Markdown",
    }
    for name, description in definitions.items():
        command = sub.add_parser(name, parents=[common], help=description)
        if name == "shocks":
            command.add_argument("--events", type=Path, default=Path("configs/events.yaml"))
        if name == "forecast":
            command.add_argument("--realized-variance", action="store_true")
        if name == "timeseries":
            command.add_argument("--cached-only", action="store_true",
                                 help="use processed archives and report months with missing coverage")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = getattr(args, "results_dir", Path("results"))
    data = getattr(args, "data_dir", Path("data"))
    command = args.command
    try:
        if command == "report":
            print(generate(results))
            return 0
        config = load_config(getattr(args, "config", Path("configs/default.yaml")),
                             getattr(args, "overrides", []))
        if command == "download":
            if args.date and (args.start or args.end) or bool(args.start) != bool(args.end):
                cli.error("download expects --date or both --start and --end")
            first = args.date or args.start or config.dates.pilot
            for day in day_range(first, args.end or first):
                print(clean_day(day, config, data, verify_raw=True))
            return 0

        options = {}
        if command == "forecast":
            options["realized_variance"] = args.realized_variance
        if command == "shocks":
            options["events_path"] = str(args.events)
        if command == "timeseries":
            options["cached_only"] = args.cached_only
        run = experiments.Run(command, config, data, results, **options)
        if command == "shocks":
            experiments.shocks(run, args.events)
        elif command == "forecast":
            experiments.forecast(run, args.realized_variance)
        elif command == "timeseries":
            experiments.timeseries(run, args.cached_only)
        else:
            getattr(experiments, command.replace("-", "_"))(run)
        print(run.path)
        return 0
    except (ValueError, OSError, KeyError, TypeError, YAMLError) as error:
        print(f"hawkesbtc {command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
