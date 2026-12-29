#!/usr/bin/env python3
"""Build two disjoint sets of additional CASIA test images and new lines of seen Vis documents."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from build_evidence_holdout import casia_rows, publish_manifests, vis_candidates, vis_rows
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import (
    CASIA,
    LOCAL,
    content,
    eligible,
    grams,
    locked_rows,
    pixel_hash,
)

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/datasets/line_transfer.lock.json"
# Keep all 16 contiguous pilot test blocks closed. Do not read their annotations.
RESERVED = list(range(52, 68))
SEED = 20261228


def priority(idx):
    return sha256(f"lines/{SEED}/{idx}".encode()).digest()


def two_samples(labels, blocked, used, forbidden, quota=8):
    """First a label-agnostic draw among legible lines, then the remaining novel passages."""
    blocks = defaultdict(list)
    for idx, text in enumerate(labels):
        if idx not in used and idx // 80 not in blocked and eligible(text):
            blocks[idx // 80].append(idx)
    main, rest = [], []
    for group, items in sorted(blocks.items()):
        order = sorted(items, key=priority)
        main.extend(order[:quota])
        rest.extend(order[quota:])
    extra, unique = [], set()
    # Both slices are evaluated once, without parameter selection between them.
    for idx in sorted(rest, key=priority):
        key = content(labels[idx])
        if key in unique or not grams(key).isdisjoint(forbidden):
            continue
        unique.add(key)
        extra.append(idx)
    return main, extra


def prior_rows(bench):
    history = [r for s in LOCAL for r in read_rows(bench / "public_mini" / (s + ".jsonl"))]
    for s in ("vis_followup", "hwdb_followup"):
        path = bench / "evidence_lines" / (s + ".jsonl")
        lock = read(LOCK.with_name("evidence_lines.lock.json"))
        if digest(path) != lock["manifests"][s]:
            raise ValueError("Changed prior cohort")
        history.extend(read_rows(path))
    return history


def select(bench, labels, pilot, history):
    old = history + locked_rows(pilot, "train") + locked_rows(pilot, "validation")
    forbidden = {g for r in old for g in grams(content(r["gt"]))}
    used = {r["meta"]["row_index"] for r in history if r["sample_id"].startswith("hwdb_")}
    main, extra = two_samples(labels, RESERVED, used, forbidden)
    quotas = [({"typo"}, 11), ({"normal_exact", "normal_handwriting"}, 48), ({"other_gec"}, 133)]
    return dict(
        seed=SEED,
        test_sha256=CASIA["test"],
        excluded_blocks=RESERVED,
        casia_main=main,
        casia_extra=extra,
        vis=vis_candidates(bench, history, quotas),
        pilot_exclusions={s: digest(pilot / (s + ".jsonl")) for s in ("train", "validation")},
    )


def publish(bench, path, labels, lock, history):
    if (lock["test_sha256"], lock["seed"], lock["excluded_blocks"]) != (
        CASIA["test"],
        SEED,
        RESERVED,
    ):
        raise ValueError("Wrong transfer lock")
    ids = lock["casia_main"] + lock["casia_extra"]
    if any(i // 80 in RESERVED or not 0 <= i < len(labels) for i in ids) or len(ids) != len(
        set(ids)
    ):
        raise ValueError("Blocked or repeated test images")
    casia = casia_rows(bench, path, labels, ids, split="test")
    vis = vis_rows(bench, lock["vis"], "local_transfer")
    if len({r["group_id"] for r in vis}) != len(vis):
        raise ValueError("Repeated VisCGEC group")
    pixels = set()
    samples = {r["sample_id"] for r in history}
    for r in history:
        if r.get("pixel_sha256"):
            pixels.add(r["pixel_sha256"])
        else:
            with Image.open(bench / r["image"]) as im:
                pixels.add(pixel_hash(im))
    for row in vis + casia:
        if row["sample_id"] in samples or row["pixel_sha256"] in pixels:
            raise ValueError(f"Image collision at {row['sample_id']}")
        pixels.add(row["pixel_sha256"])
    pivot = len(lock["casia_main"])
    batches = dict(hwdb_test8=casia[:pivot], hwdb_passage=casia[pivot:], vis_transfer=vis)
    for name, rows in batches.items():
        print(name, len(rows), len({r["group_id"] for r in rows}))
    return publish_manifests(bench, batches, lock.get("manifests"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--init-from-pilot", type=Path)
    args = p.parse_args()
    if digest(args.test) != CASIA["test"]:
        raise ValueError("Expected pinned Teklia test file")
    # Only the text column is required for selection. Reserved rows are not used.
    labels = pq.read_table(args.test, columns=["text"])["text"]
    labels = [x.as_py() if i // 80 not in RESERVED else None for i, x in enumerate(labels)]
    history = prior_rows(args.bench)
    if args.init_from_pilot:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = select(args.bench, labels, args.init_from_pilot, history)
    else:
        lock = read(LOCK)
    hashes = publish(args.bench, args.test, labels, lock, history)
    if args.init_from_pilot:
        save(LOCK, dict(lock, manifests=hashes))


if __name__ == "__main__":
    main()
