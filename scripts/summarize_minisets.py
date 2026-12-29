#!/usr/bin/env python3
"""Join per-dataset line and scope comparisons on their original, complete denominators."""

import argparse
from pathlib import Path

from ocr_mech.report.evidence_tables import read_csv, write_table
from ocr_mech.report.minisets import comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--subset", action="store_true", help="Accept a subset of complete cohorts for inspection"
    )
    args = parser.parse_args()
    table = comparisons(read_csv(args.input), complete=not args.subset)
    print(write_table(table, args.output), "matched miniset results")
