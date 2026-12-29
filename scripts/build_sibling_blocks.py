#!/usr/bin/env python3
"""Verify disjoint sibling strips with the original mini region selection code."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import build_mini_suite as original
from build_word_controls import LOCK as PARENT
from ocr_mech.config import digest, read
from ocr_mech.data import sibling_blocks
from ocr_mech.data.server import write_rows


LOCK = PARENT.with_name("sibling_blocks.lock.json")


def build():
    root = original.BENCH_ROOT
    # The legacy selector writes debug crops even when a region is later rejected.
    folder = original.CROPS_DIR
    with TemporaryDirectory(dir=root) as work:
        try:
            original.CROPS_DIR = Path(work)
            rows, rejected = sibling_blocks.build(root, PARENT, original.crop_chaos_strips)
        finally:
            original.CROPS_DIR = folder
    path = root / "sibling_blocks/manifest.jsonl"
    write_rows(path, rows)
    return dict(
        parent=digest(PARENT), selector=digest(original.__file__), builder=digest(sibling_blocks.__file__),
        file=digest(path), n=len(rows), groups=len({r["group_id"] for r in rows}),
        targets=sum(len(r["spans"]) for r in rows), rejected_targets=rejected,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    record = build()
    if args.freeze:
        with LOCK.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    elif record != read(LOCK):
        raise ValueError("Different sibling strips")
    print(record)
