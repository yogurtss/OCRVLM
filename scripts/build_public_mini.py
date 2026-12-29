#!/usr/bin/env python3
"""Rebuild the fixed public splits. A download is opt-in and limited to selected pages."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_mech.config import digest, load, read, save
from ocr_mech.data.omnidoc16 import ANNOTATION_SHA256 as ANNOTATION_SHA
from ocr_mech.data.omnidoc16 import REVISION
from ocr_mech.data.public_mini import (
    candidates,
    crop,
    excluded_pages,
    select,
)
from ocr_mech.data.server import validate_manifest, write_rows

CFG = ROOT / "configs/datasets/public_mini.yaml"
LOCK = CFG.with_suffix(".lock.json")


def obtain(path, relative, download, expected=None):
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{path} missing. Supply the pinned release or pass --download."
            )
        url = f"https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/{REVISION}/{quote(relative)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        for retry in range(4):
            try:
                with urlopen(url, timeout=60) as stream:
                    data = stream.read()
                if expected and sha256(data).hexdigest() != expected:
                    raise ValueError(f"Digest mismatch: {relative}")
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(path)
                break
            except OSError:
                if retry == 3:
                    raise
                time.sleep(2**retry)
    if expected and digest(path) != expected:
        raise ValueError(f"Wrong revision: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--init-lock", action="store_true", help="Only for initial selection with all history files"
    )
    parser.add_argument(
        "--check-history", action="store_true", help="Require and verify historical exclusion lists"
    )
    args = parser.parse_args()
    root = args.bench_root.resolve()
    dest = root / "public_mini"
    raw = root / "raw/OmniDocBench"
    cfg = load(CFG)
    ann = raw / "OmniDocBench.json"
    pages = read(obtain(ann, ann.name, args.download, ANNOTATION_SHA))
    history = [root / p for p in cfg["history"]]
    if args.init_lock:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        lock = dict(
            revision=REVISION,
            annotation_sha256=ANNOTATION_SHA,
            excluded_pages=excluded_pages(pages, history),
            config_sha256=digest(CFG),
        )
    else:
        lock = read(LOCK)
        if (
            lock["config_sha256"] != digest(CFG)
            or lock["revision"] != REVISION
            or lock["annotation_sha256"] != ANNOTATION_SHA
        ):
            raise ValueError("Pinned dataset or selection changed")
    excluded = set(lock["excluded_pages"])
    if args.check_history and set(excluded_pages(pages, history)) != excluded:
        raise ValueError("Historical exclusions changed")
    splits = select(candidates(pages, excluded), cfg["quotas"], cfg["seed"])
    rows = splits["dev"] + splits["test"]
    selected = [r["sample_id"] for r in rows]
    if not args.init_lock and selected != lock["sample_ids"]:
        raise ValueError("Selection changed")
    print(f"{len(excluded)} excluded pages, {len(selected)} distinct source groups", flush=True)

    def materialize(row):
        name = row["meta"]["parent_page"]
        if Path(name).name != name:
            raise ValueError(name)
        path = raw / "images" / name
        if not path.exists():
            path = dest / "pages" / name
        obtain(
            path, f"images/{name}", args.download, lock.get("page_sha256", {}).get(row["sample_id"])
        )
        crop(row, pages[row["meta"]["page_index"]], path, root)
        return digest(path)

    with ThreadPoolExecutor(max_workers=5) as workers:
        hashes = dict(zip(selected, workers.map(materialize, rows), strict=True))
    if len({r["pixel_sha256"] for r in rows}) != len(rows) or len(set(hashes.values())) != len(
        rows
    ):
        raise ValueError("Duplicate page or crop")
    for split, records in splits.items():
        path = dest / f"{split}.jsonl"
        write_rows(path, records)
        validate_manifest(path, root, [dest / "dev.jsonl"] if split == "test" else [])
        print(split, len(records), digest(path))
    if args.init_lock:
        save(LOCK, dict(lock, sample_ids=selected, page_sha256=hashes))
    save(
        dest / "summary.json",
        dict(
            lock_sha256=digest(LOCK),
            seed=cfg["seed"],
            manifests={k: digest(dest / f"{k}.jsonl") for k in splits},
        ),
    )


if __name__ == "__main__":
    main()
