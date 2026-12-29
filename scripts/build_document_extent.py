#!/usr/bin/env python3
"""Controlled thumbnail study using paired digital and photographed natural_dev blocks."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows, validate_manifest, write_rows

LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/evidence_docs.lock.json"
MAX_SIDE = 384


def reduced(rgb):
    out = rgb.copy()
    out.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS, reducing_gap=None)
    return out


def paired_text(rows):
    accepted = {"omnidocbench_block", "real5_omnidocbench_block"}
    kept = [r for r in rows if r["source"] in accepted and r["task"] == "text"]
    by_id = {r["sample_id"]: r for r in kept}
    if len(by_id) != len(kept):
        raise ValueError("Repeated source block")
    clear = [k for k in by_id if by_id[k]["source"] == "omnidocbench_block"]
    counterparts = []
    for item in kept:
        if item["source"] == "real5_omnidocbench_block":
            key = item["meta"]["paired_clear_block_id"]
            if key not in by_id or any(item[f] != by_id[key][f] for f in ("gt", "group_id")):
                raise ValueError("Unmatched photograph")
            counterparts.append(key)
    if not counterparts or Counter(counterparts) != Counter(clear):
        raise ValueError("Incomplete pairs")
    return kept


def build(root, source, expected, *, include_structures=False):
    batches = {"natural_text": [], "small_text": []}
    target = root / "evidence_docs"
    images = target / "thumbnail"
    images.mkdir(exist_ok=True, parents=True)
    for item in paired_text(read_rows(source)):
        with Image.open(root / item["image"]) as f:
            rgb = f.convert("RGB")
        for name, rendered in (("natural_text", rgb), ("small_text", reduced(rgb))):
            pixels = sha256(rendered.tobytes()).hexdigest()
            row = dict(item, split=name, pixel_sha256=pixels, dimensions=list(rendered.size))
            if name == "small_text":
                path = images / f"{pixels}.png"
                if path.exists():
                    with Image.open(path) as f:
                        if f.size != rendered.size or sha256(f.tobytes()).hexdigest() != pixels:
                            raise ValueError("Mismatched thumbnail")
                else:
                    rendered.save(path)
                row["image"] = str(path.relative_to(root))
            batches[name].append(row)
    lock = dict(source=digest(source), max_side=MAX_SIDE, manifests={})
    excludes = [
        root / "public_mini" / (s + ".jsonl")
        for s in ("dev", "test", "screen_check", "screen_repeat")
    ]
    if include_structures:
        batches["natural_blocks"] = [r for r in read_rows(source) if r["task"] in ("formula", "table")]
    with TemporaryDirectory(dir=target) as temp:
        pending = {}
        for name, batch in batches.items():
            path = Path(temp) / (name + ".jsonl")
            write_rows(path, batch)
            validate_manifest(path, root, excludes)
            if name == "natural_blocks":
                # This unresized selection is separate from the thumbnail experiment.
                if digest(path) != "9d9dd88b8655c20698369399a00ae2317a1f46e097690b54b3737423ed0acbde":
                    raise ValueError("Changed table and formula roster")
            else:
                lock["manifests"][name] = digest(path)
            dest = target / path.name
            if dest.exists():
                if digest(dest) != digest(path):
                    raise ValueError("Refusing to replace an existing image roster")
            else:
                pending[path] = dest
        if expected is not None and expected != lock:
            raise ValueError("Source or rendering changed")
        for path, dest in pending.items():
            path.replace(dest)
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--init", action="store_true")
    p.add_argument("--include-structures", action="store_true")
    args = p.parse_args()
    if LOCK.exists() == args.init:
        p.error("Use --init only when creating the first local lock")
    expected = None if args.init else read(LOCK)
    source = args.bench / "public_mini/natural_dev.jsonl"
    lock = build(args.bench, source, expected, include_structures=args.include_structures)
    if args.init:
        save(LOCK, lock)
    print(lock)


if __name__ == "__main__":
    main()
