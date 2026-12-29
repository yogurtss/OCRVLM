#!/usr/bin/env python3
"""Recreate the short Chinese comparison from the full mini scores."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from ocr_mech.report import final_mini
from ocr_mech.report.evidence_tables import write_table


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--scores", type=Path, default=Path("runs/evidence/final-audit/scores.csv"))
    cli.add_argument("--csv", type=Path, default=Path("runs/evidence/final-mini.csv"))
    cli.add_argument("--markdown", type=Path, default=Path("runs/evidence/final-mini.md"))
    args = cli.parse_args()
    if len({p.resolve() for p in (args.scores, args.csv, args.markdown)}) != 3:
        cli.error("Input and outputs must use separate paths")
    with args.scores.open(encoding="utf-8") as stream:
        result = final_mini.merge(csv.DictReader(stream))
    print(write_table(result, args.csv), "paired rows")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    links = final_mini.report_links(args.markdown, args.csv, args.scores)
    args.markdown.write_text(final_mini.render(result, links=links), encoding="utf-8")
