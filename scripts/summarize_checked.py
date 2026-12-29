#!/usr/bin/env python3
"""Create the joint native-metric table from verified aggregate inputs only."""

from argparse import ArgumentParser
from pathlib import Path

from ocr_mech.config import digest, save
from ocr_mech.report import checked_table
from ocr_mech.report.evidence_tables import read_csv, write_table


SOURCES = ("revisions", "spaced-blocks", "checked", "checked-direct", "checked-dev")


def summarize(files, output):
    targets = [output.with_suffix(suffix) for suffix in (".csv", ".md", ".inputs.json")]
    sources = {str(f): digest(f) for f in files}
    if len(sources) != len(SOURCES) or {f.resolve() for f in files} & {f.resolve() for f in targets}:
        raise ValueError("Need five distinct summaries and an independent destination")
    rows = checked_table.assemble(*(read_csv([f]) for f in files))
    report = checked_table.render(rows)
    if any(sources[str(f)] != digest(f) for f in files):
        raise ValueError("Input changed while preparing the table")
    print(write_table(rows, targets[0]), "comparisons", targets[0])
    targets[1].write_text(report, encoding="utf8")
    save(targets[2], dict(inputs=sources, outputs={str(f): digest(f) for f in targets[:2]}))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("docs/records/evidence"),
                     help="Directory containing published summaries")
    cli.add_argument("--from-runs", action="store_true",
                     help="Interpret --source as a root of fresh local experiment outputs")
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/checked-table.csv"))
    opts = cli.parse_args()
    files = [opts.source / (name + ("/scores.csv" if opts.from_runs and name != "revisions" else ".csv"))
             for name in SOURCES]
    summarize(files, opts.output)
