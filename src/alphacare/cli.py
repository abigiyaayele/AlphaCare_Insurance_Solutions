"""Command line: `alphacare run` does everything."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from alphacare.audit_2024 import audit
from alphacare.config import load_config
from alphacare.pipeline import STAGES, run_all
from alphacare.reporting import write_json
from alphacare.scoring import score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alphacare", description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run every stage")
    for name, stage in STAGES.items():
        commands.add_parser(name, help=(stage.__doc__ or "").strip())
    commands.add_parser("audit-2024", help="check the archived 2024 notebooks")
    scoring = commands.add_parser("score", help="score a CSV file of cars")
    scoring.add_argument("input", type=Path)
    scoring.add_argument("--output", type=Path, default=Path("reports/scores.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        if args.command == "run":
            run_all(config)
        elif args.command == "audit-2024":
            report = audit(config.root / "notebooks" / "archive_2024")
            write_json(report, config.reports / "audit_2024.json")
            for finding in report["findings"]:
                mark = "confirmed" if finding["confirmed"] else "NOT CONFIRMED"
                print(f"[{mark}] {finding['question']} {finding['problem']}")
        elif args.command == "score":
            # Car ids look like numbers, and reading them as numbers would drop zeros.
            result = score(pd.read_csv(args.input, dtype={"car_id": str}), config)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.round(3).to_csv(args.output, index=False)
            print(result.round(2).to_string(index=False))
        else:
            STAGES[args.command](config)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
