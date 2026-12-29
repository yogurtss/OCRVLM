#!/usr/bin/env python3
"""Build tables for all matched cohorts using either the published summaries or the local runs."""

from argparse import ArgumentParser
from pathlib import Path

from ocr_mech.config import digest, save
from ocr_mech.report import repair_table as report
from ocr_mech.report.evidence_tables import read_csv, write_table


def summarize(source, output, from_runs=False):
    paths = {(batch, mode): source/f"repair-{batch}{'/' if from_runs else '-'}{mode}.csv"
             for batch in ("history", *report.SPLITS) for mode in report.SCOPE}
    previous = source/"checked-table.csv"
    destinations = [output.with_suffix(s) for s in (".csv", ".md", ".inputs.json")]
    inputs = {str(f): digest(f) for f in [*paths.values(), previous]}
    if {d.resolve() for d in destinations} & {Path(p).resolve() for p in inputs}:
        raise ValueError("Would overwrite a source table")
    records = {k: list(read_csv([p])) for k, p in paths.items()}
    result = report.assemble(read_csv([previous]), records)
    text = report.render(result)
    if any(digest(f) != h for f, h in inputs.items()):
        raise ValueError("Source table changed while summarizing")
    print(write_table(result, destinations[0]), "comparisons", destinations[0])
    destinations[1].write_text(text, encoding="utf8")
    save(destinations[2], dict(inputs=inputs, outputs={str(p): digest(p) for p in destinations[:2]}))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("docs/records/evidence"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/repair-table.csv"))
    p.add_argument("--from-runs", action="store_true")
    args = p.parse_args()
    summarize(args.source, args.output, args.from_runs)
