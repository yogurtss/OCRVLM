#!/usr/bin/env python3
"""Select distinct local images after the 441-line comparison, before decoding."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from build_evidence_holdout import casia_rows, publish_manifests, vis_candidates, vis_rows
from build_grid_check import LOCK as PREVIOUS, history
from build_line_recheck import verify
from build_line_transfer import RESERVED
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import CASIA, content, eligible, grams, pixel_hash

SEED = 20261231
LOCK = PREVIOUS.with_name("cell_retest.lock.json")


def draw(labels, exclude, quota=4):
    def priority(i):
        return sha256(f"cells/{SEED}/{i}".encode()).digest()

    by_block = defaultdict(list)
    for i, text in enumerate(labels):
        if i // 80 not in RESERVED and i not in exclude and eligible(text):
            by_block[i // 80].append(i)
    return [i for g in sorted(by_block) for i in sorted(by_block[g], key=priority)[:quota]]


def previous(bench):
    past = history(bench)
    for suite, expected in read(PREVIOUS)["manifests"].items():
        path = bench / "evidence_lines" / (suite + ".jsonl")
        if digest(path) != expected:
            raise ValueError("Different underlying grid selection")
        past.extend(read_rows(path))
    return past


def neighbors(root, used):
    indices = set()
    for batch in ("grid", "recheck", "test"):
        path = root / batch
        info = read(path / "run.json")
        if info["source"] != CASIA["test"] or info["split"] != batch:
            raise ValueError("Unexpected registration")
        targets = set()
        for file in path.glob("[0-9]*.json"):
            record = read(file)
            if record["index"] not in used or record["index"] in targets:
                raise ValueError("Repeated or unknown target")
            targets.add(record["index"])
            for link in record["links"].values():
                indices.update((link["donor"], link["control"]))
        if len(targets) != info["n"]:
            raise ValueError("Missing registration")
    return indices


def select(past, labels, bench, alignment):
    old = {r["meta"]["row_index"] for r in past if r["sample_id"].startswith("hwdb_")}
    forbidden = old | neighbors(alignment, old)
    chosen = draw(labels, forbidden)
    counts = Counter(i // 80 for i in chosen)
    if len(counts) != 115 or set(counts.values()) != {4}:
        raise ValueError("Expected 115 blocks with four lines each")
    kinds = {"typo", "normal_exact", "normal_handwriting", "other_gec"}
    return dict(
        seed=SEED, previous=digest(PREVIOUS), source=CASIA["test"], reserved=RESERVED,
        exclusions=sha256(str(sorted(forbidden)).encode()).hexdigest(),
        hwdb=chosen, vis=vis_candidates(bench, past, [(kinds, 48)]),
    )


def main(args):
    if args.init and LOCK.exists():
        raise FileExistsError(LOCK)
    if digest(args.test) != CASIA["test"]:
        raise ValueError("Different CASIA test file")
    past = previous(args.bench)
    column = pq.read_table(args.test, columns=["text"])["text"]
    labels = [None if i // 80 in RESERVED else v.as_py() for i, v in enumerate(column)]
    lock = select(past, labels, args.bench, args.alignment)
    stored = {} if args.init else read(LOCK)
    if not args.init and lock != {k: v for k, v in stored.items() if k != "manifests"}:
        raise ValueError("Unexpected sampling change")
    hwdb = casia_rows(args.bench, args.test, labels, lock["hwdb"], split="test")
    vis = vis_rows(args.bench, lock["vis"], "local_cells")
    if len(vis) != 48 or len({r["group_id"] for r in vis}) != len(vis):
        raise ValueError("Expected 48 earlier documents, one new line apiece")
    for r in past:
        if not r.get("pixel_sha256"):
            with Image.open(args.bench / r["image"]) as source:
                r["pixel_sha256"] = pixel_hash(source)
    verify(past, hwdb + vis)
    cohorts = dict(hwdb_cells=hwdb, vis_cells=vis)
    expected = None if args.init else stored["manifests"]
    files = publish_manifests(args.bench, cohorts, expected)
    if args.init:
        save(LOCK, dict(lock, manifests=files))
    for name, rows in cohorts.items():
        prior = {g for r in past if r["source"] == rows[0]["source"] for g in grams(content(r["gt"]))}
        reused = sum(not prior.isdisjoint(grams(content(r["gt"]))) for r in rows)
        print(name, len(rows), "images,", reused, "with a prior eight-character match")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--init", action="store_true")
    main(parser.parse_args())
