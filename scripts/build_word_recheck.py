#!/usr/bin/env python3
"""Construct the preselected additional ordinary word controls and verify parent manifests."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from build_funsd_pairs import SHA256
from build_word_controls import LOCK as PARENT
from ocr_mech.config import digest, read
from ocr_mech.data.server import write_rows
from ocr_mech.data.word_recheck import build


LOCK = PARENT.with_name("word_recheck.lock.json")
SUITES = ("development", "regression", "repeat", "siblings", "ordinary", "controls")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--archive", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    old = PARENT.with_name("word_regions.lock.json")
    if digest(old) != read(PARENT)["parent"] or digest(args.archive) != SHA256:
        raise ValueError("Different base sample or archive")
    parents = read(old)["sets"] | read(PARENT)["sets"]
    root = args.bench / "word_regions"
    for name in SUITES:
        if digest(root / (name + ".jsonl")) != parents[name]["digest"]:
            raise ValueError(f"Unexpected parent inputs for {name}")
    rows = list(build(args.bench, args.archive, SUITES))
    path = root / "extra_form.jsonl"
    if not rows or len(set(r["sample_id"] for r in rows)) != len(rows):
        raise ValueError("Repeated or missing control")
    write_rows(path, rows)
    record = dict(
        parent=digest(PARENT), archive=SHA256, n=len(rows), file=digest(path),
        pages=len({r["group_id"] for r in rows}), kinds=dict(Counter(r["kind"] for r in rows)),
    )
    if args.freeze:
        with LOCK.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    elif read(LOCK) != record:
        raise ValueError("Control selection changed")
    print(record)
