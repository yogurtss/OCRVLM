#!/usr/bin/env python3
"""Verify the source pages and generate untouched words within the existing research scope."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from build_funsd_pairs import SHA256
from ocr_mech.config import digest, read
from ocr_mech.data.server import write_rows
from ocr_mech.data.word_controls import build

LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/word_controls.lock.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", default=Path("runs/tri_audit/funsd.zip"), type=Path)
    p.add_argument(
        "--bench-root", default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks"), type=Path
    )
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if digest(args.archive) != SHA256:
        raise ValueError("Wrong FUNSD input archive")
    old = LOCK.parent / "word_regions.lock.json"
    sets, excluded = build(args.bench_root, args.archive, old)
    base = args.bench_root / "word_regions"
    output = dict(parent=digest(old), funsd=SHA256, skipped_intersections=excluded, sets={})
    history = {
        r["pixel_sha256"]
        for s in ("development", "regression", "repeat", "ordinary")
        for r in map(json.loads, (base / (s + ".jsonl")).read_text().splitlines())
    }
    for key, rows in sets.items():
        ids = {r["sample_id"] for r in rows}
        hashes = {r["pixel_sha256"] for r in rows}
        if len(ids) != len(rows) or hashes & history:
            raise ValueError("Duplicate key or previously used image")
        history.update(hashes)
        dest = base / (key + ".jsonl")
        write_rows(dest, rows)
        entry = dict(
            n=len(rows),
            images=len(hashes),
            groups=len({r["group_id"] for r in rows}),
            strata=dict(Counter(r["kind"] for r in rows)),
            digest=digest(dest),
        )
        output["sets"][key] = entry
        print(key, entry)
    if args.freeze:
        with LOCK.open("x") as f:
            json.dump(output, f, indent=2)
            f.write("\n")
    elif read(LOCK) != output:
        raise ValueError("Word control selection changed")


if __name__ == "__main__":
    main()
