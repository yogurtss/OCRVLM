#!/usr/bin/env python3
"""Build a portable, offline results page from paired aggregate CSV files."""

import argparse
from itertools import chain
from pathlib import Path

from ocr_mech.report.evidence_tables import read_csv
from ocr_mech.report.explorer import build_explorer, cdm_rows, word_rows

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", required=True, type=Path, nargs="+")
    p.add_argument("--cdm", default=[], type=Path, nargs="+")
    p.add_argument("--votes", default=[], type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    comparisons = chain(read_csv(args.native), cdm_rows(args.cdm), word_rows(args.votes))
    print(build_explorer(comparisons, Path(__file__).with_suffix(".html"), args.output), "panels")
