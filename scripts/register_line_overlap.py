#!/usr/bin/env python3
"""Register overlapping CASIA crops before loading any OCR output or transcript."""

import argparse
from pathlib import Path

from ocr_mech.config import digest, read, save
from ocr_mech.data import line_overlap

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = {
    "validation": ("evidence_lines", "validation_sha256", "excluded_validation_blocks", ["casia"]),
    "test": ("line_transfer", "test_sha256", "excluded_blocks", ["casia_main", "casia_extra"]),
    "recheck": ("line_recheck", "test_sha256", "excluded", ["hwdb"]),
    "grid": ("grid_check", "test_sha256", "reserved", ["hwdb"]),
}


def specification(split, source):
    name, digest_name, key, groups = PROTOCOLS[split]
    path = ROOT / "configs/datasets" / (name + ".lock.json")
    lock = read(path)
    if digest(source) != lock[digest_name]:
        raise ValueError("Mismatched CASIA file")
    ids = [i for group in groups for i in lock[group]]
    info = dict(
        source=lock[digest_name],
        lock=digest(path),
        method=digest(line_overlap.__file__),
        split=split,
        n=len(ids),
    )
    return info, ids, set(lock[key])


def main():
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=list(PROTOCOLS), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    spec, indices, excluded = specification(args.split, args.source)
    spec["opencv"] = cv2.__version__
    folder = args.output / args.split
    index = folder / "run.json"
    if index.exists() and read(index) != spec:
        raise ValueError("Registration conditions changed")
    save(index, spec)
    todo = [i for i in indices if not (folder / f"{i:05d}.json").exists()]
    if todo:
        for j, (i, links) in enumerate(line_overlap.register(args.source, todo, excluded), 1):
            save(folder / f"{i:05d}.json", dict(index=i, links=links))
            if j % 40 == 0 or j == len(todo):
                print(args.split, j, "of", len(todo), flush=True)
    records = [read(folder / f"{i:05d}.json") for i in indices]
    if [r["index"] for r in records] != indices:
        raise ValueError("Registration index mismatch")
    print(len(records), "targets", sum(len(r["links"]) for r in records), "links")


if __name__ == "__main__":
    main()
