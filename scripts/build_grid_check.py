#!/usr/bin/env python3
"""One more comparison on new images in the local document and file-block pool."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from build_evidence_holdout import casia_rows, publish_manifests, vis_candidates, vis_rows
from build_line_recheck import LOCK as PREVIOUS, combined_history, verify
from build_line_transfer import RESERVED
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import CASIA, eligible, pixel_hash

LOCK = PREVIOUS.with_name("grid_check.lock.json")
SEED = 20261230


def draw(labels, seen, quota=3):
    def rank(i):
        return sha256(f"grid/{SEED}/{i}".encode()).digest()

    pool = defaultdict(list)
    for i, label in enumerate(labels):
        if i // 80 not in RESERVED and i not in seen and eligible(label):
            pool[i // 80].append(i)
    return [k for g in sorted(pool) for k in sorted(pool[g], key=rank)[:quota]]


def history(bench):
    rows = combined_history(bench)
    for suite, expected in read(PREVIOUS)["manifests"].items():
        src = bench / "evidence_lines" / (suite + ".jsonl")
        if digest(src) != expected:
            raise ValueError("Changed recheck manifest")
        rows.extend(read_rows(src))
    return rows


def select(bench, alignment, labels, rows):
    used = {r["meta"]["row_index"] for r in rows if r["sample_id"].startswith("hwdb_")}
    earlier = set()
    for split in ("test", "recheck"):
        info = read(alignment / split / "run.json")
        if info["source"] != CASIA["test"] or info["split"] != split:
            raise ValueError("Wrong registration source")
        trace = list((alignment / split).glob("[0-9]*.json"))
        if len(trace) != info["n"]:
            raise ValueError("Incomplete previous registration")
        for path in trace:
            record = read(path)
            if record["index"] not in used:
                raise ValueError("Unexpected registered image")
            for other in record["links"].values():
                earlier.update((other["control"], other["donor"]))
    kinds = {"typo", "normal_exact", "normal_handwriting", "other_gec"}
    return dict(
        previous=digest(PREVIOUS), seed=SEED, test_sha256=CASIA["test"], reserved=RESERVED,
        hwdb=draw(labels, used | earlier), vis=vis_candidates(bench, rows, [(kinds, 96)]),
        registered=len(earlier),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    p.add_argument("--init", action="store_true")
    args = p.parse_args()
    if digest(args.test) != CASIA["test"]:
        raise ValueError("Unknown source")
    col = pq.read_table(args.test, columns=["text"])["text"]
    labels = [v.as_py() if i // 80 not in RESERVED else None for i, v in enumerate(col)]
    rows = history(args.bench)
    if args.init:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = select(args.bench, args.alignment, labels, rows)
    else:
        lock = read(LOCK)
    if (
        lock["previous"] != digest(PREVIOUS) or lock["seed"] != SEED
        or lock["test_sha256"] != CASIA["test"] or lock["reserved"] != RESERVED
        or any(i // 80 in RESERVED for i in lock["hwdb"])
    ):
        raise ValueError("Selection protocol changed")
    for row in rows:
        if not row.get("pixel_sha256"):
            with Image.open(args.bench / row["image"]) as im:
                row["pixel_sha256"] = pixel_hash(im)
    hwdb = casia_rows(args.bench, args.test, labels, lock["hwdb"], split="test")
    vis = vis_rows(args.bench, lock["vis"], "local_grid")
    if len({r["group_id"] for r in vis}) != len(vis):
        raise ValueError("Repeated document")
    verify(rows, hwdb + vis)
    batches = dict(hwdb_grid=hwdb, vis_grid=vis)
    hashes = publish_manifests(args.bench, batches, lock.get("manifests"))
    if args.init:
        save(LOCK, dict(lock, manifests=hashes))
    for key, value in batches.items():
        print(key, len(value), "lines", len({r["group_id"] for r in value}), "groups")


if __name__ == "__main__":
    main()
