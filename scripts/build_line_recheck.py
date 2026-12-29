#!/usr/bin/env python3
"""Freeze additional single-line images without drawing from protected files or documents."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from build_evidence_holdout import casia_rows, publish_manifests, vis_candidates, vis_rows
from build_line_transfer import LOCK as TRANSFER, RESERVED, prior_rows
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import CASIA, eligible, pixel_hash

LOCK = TRANSFER.with_name("line_recheck.lock.json")
SEED = 20261229


def combined_history(bench):
    history = prior_rows(bench)
    for suite, sha in read(TRANSFER)["manifests"].items():
        file = bench / "evidence_lines" / (suite + ".jsonl")
        if digest(file) != sha:
            raise ValueError(f"Unexpected prior file {file}")
        history.extend(read_rows(file))
    return history


def draw(labels, used, quota=4):
    def rank(i):
        return sha256(f"recheck/{SEED}/{i}".encode()).digest()

    groups = defaultdict(list)
    for i, label in enumerate(labels):
        if i // 80 not in RESERVED and i not in used and eligible(label):
            groups[i // 80].append(i)
    return [i for g in sorted(groups) for i in sorted(groups[g], key=rank)[:quota]]


def select(bench, labels, history, vis_count=128):
    known = {r["meta"]["row_index"] for r in history if r["sample_id"].startswith("hwdb_")}
    kinds = {"normal_exact", "normal_handwriting", "typo", "other_gec"}
    return dict(
        seed=SEED,
        test_sha256=CASIA["test"],
        transfer_digest=digest(TRANSFER),
        excluded=RESERVED,
        hwdb=draw(labels, known),
        vis=vis_candidates(bench, history, [(kinds, vis_count)]),
    )


def verify(history, new):
    seen = {r["sample_id"] for r in history}
    pixels = {r["pixel_sha256"] for r in history}
    for r in new:
        if r["sample_id"] in seen or r["pixel_sha256"] in pixels:
            raise ValueError(f"Repeated line {r['sample_id']}")
        seen.add(r["sample_id"])
        pixels.add(r["pixel_sha256"])


def publish(bench, path, labels, history, lock):
    if (
        lock["excluded"] != RESERVED
        or lock["test_sha256"] != CASIA["test"]
        or (lock["seed"] != SEED or lock["transfer_digest"] != digest(TRANSFER))
    ):
        raise ValueError("Wrong recheck inputs")
    known = {r["meta"]["row_index"] for r in history if r["sample_id"].startswith("hwdb_")}
    if lock["hwdb"] != draw(labels, known):
        raise ValueError("Unexpected CASIA draw")
    casia = casia_rows(bench, path, labels, lock["hwdb"], split="test")
    vis = vis_rows(bench, lock["vis"], "local_recheck")
    if len({r["group_id"] for r in vis}) != len(vis):
        raise ValueError("Repeated VisCGEC group")
    for r in history:
        if not r.get("pixel_sha256"):
            with Image.open(bench / r["image"]) as im:
                r["pixel_sha256"] = pixel_hash(im)
    verify(history, casia + vis)
    batches = dict(hwdb_recheck=casia, vis_recheck=vis)
    for name, rows in batches.items():
        print(name, len(rows), len({r["group_id"] for r in rows}))
    return publish_manifests(bench, batches, lock.get("manifests"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    if digest(args.test) != CASIA["test"]:
        raise ValueError("Expected pinned Teklia test file")
    column = pq.read_table(args.test, columns=["text"])["text"]
    labels = [x.as_py() if i // 80 not in RESERVED else None for i, x in enumerate(column)]
    history = combined_history(args.bench)
    if args.init:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = select(args.bench, labels, history)
    else:
        lock = read(LOCK)
    manifests = publish(args.bench, args.test, labels, history, lock)
    if args.init:
        save(LOCK, dict(lock, manifests=manifests))


if __name__ == "__main__":
    main()
