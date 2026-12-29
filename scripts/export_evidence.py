#!/usr/bin/env python3
"""Build a validated native-score appendix from one or more complete matrix score exports."""

import argparse
from pathlib import Path

from ocr_mech.report.evidence_tables import native, read_csv, supplement_documents, write_table
from ocr_mech.report.word_tables import matched_words

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", required=True, choices=("lines", "documents", "words"))
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument(
        "--supplement", type=Path, nargs="+",
        help="Additional document tables. Check shared scores and retain them only once.",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = read_csv(args.input)
    if args.supplement:
        if args.kind != "documents":
            p.error("--supplement requires --kind documents")
        rows = supplement_documents(rows, [read_csv([f]) for f in args.supplement])
    scores = matched_words(rows) if args.kind == "words" else native(rows, args.kind)
    print(write_table(scores, args.output), "native scores")
