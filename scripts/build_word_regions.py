#!/usr/bin/env python3
"""Build region-conditioned word inputs and same-font counterfactual pairs."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from ocr_mech.config import digest, read
from ocr_mech.data.faithful_words import samples, provenance
from ocr_mech.data.server import write_rows

LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/word_regions.lock.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    root = args.bench_root
    record = provenance(root)
    record["sets"] = {}
    for key, rows in samples(root):
        if len({r["sample_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate word")
        path = root / "word_regions" / (key + ".jsonl")
        write_rows(path, rows)
        info = dict(
            n=len(rows),
            pages=len({r["group_id"] for r in rows}),
            conditions=dict(Counter(r["kind"] for r in rows)),
            digest=digest(path),
        )
        record["sets"][key] = info
        print(key, info)
    if args.freeze:
        with LOCK.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    elif record != read(LOCK):
        raise ValueError("Word region inputs changed")


if __name__ == "__main__":
    main()
