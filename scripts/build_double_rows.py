#!/usr/bin/env python3
"""Build matched double-line stress tests. Keep the image-only registration frozen."""

import argparse
import io
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from score_line_overlap import load_ink
from ocr_mech.config import digest, read
from ocr_mech.data.double_rows import choose_links, merge_rows, save_pair, synthetic_pair
from ocr_mech.data.edge_position import transfer_pairs
from ocr_mech.data.server import write_rows

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/datasets/double_rows.lock.json"


def extensions(source, alignment, bench):
    links, labels = load_ink(alignment, "test", source, {})
    selected = choose_links(links, labels)
    table = pq.ParquetFile(source).read(columns=["image.bytes"])["image"]
    for i, side in selected:
        match = links[i][side]
        j = match["donor"]
        first, second = (i, j) if side == "below" else (j, i)
        with (
            Image.open(io.BytesIO(table[i].as_py()["bytes"])) as target,
            Image.open(io.BytesIO(table[j].as_py()["bytes"])) as donor,
        ):
            merged, offset = merge_rows(target, donor, match["affine"])
        yield save_pair(
            bench,
            f"merged_{i}_{j}",
            f"pair_{i // 80}",
            "merged",
            merged,
            labels[first],
            labels[second],
            complete=True,
            info=dict(target=i, donor=j, offset=offset, side=side, match=match),
        )


def artificial(bench):
    lock = read(ROOT / "configs/datasets/line_transfer.lock.json")
    for i, (a, b) in enumerate(transfer_pairs(bench, lock)):
        with Image.open(bench / a["image"]) as target, Image.open(bench / b["image"]) as donor:
            pictures = synthetic_pair(target, donor)
        for level, im in pictures.items():
            yield save_pair(
                bench,
                f"stress_{i}",
                f"pair_{i}",
                level,
                im,
                a["gt"],
                b["gt"],
                complete=level.startswith("full"),
                info=dict(target=a["sample_id"], donor=b["sample_id"]),
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--alignment", type=Path, required=True)
    ap.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    bench = args.bench_root
    groups = {
        "double_synthetic": list(artificial(bench)),
        "double_merged": list(extensions(args.source, args.alignment, bench)),
    }
    spec = {"source": digest(args.source)}
    for name, rows in groups.items():
        manifest = bench / "double_rows" / (name + ".jsonl")
        if not rows or len(set(r["pixel_sha256"] for r in rows)) != len(rows):
            raise ValueError("Expected distinct images")
        write_rows(manifest, rows)
        spec[name] = dict(
            counts=dict(Counter(r["tier"] for r in rows)),
            n=len(rows),
            groups=len(set(r["group_id"] for r in rows)),
            sha256=digest(manifest),
        )
    if args.freeze:
        with LOCK.open("x") as file:
            json.dump(spec, file, indent=2)
            file.write("\n")
    elif spec != read(LOCK):
        raise ValueError("Changed double-row experiment")
    print(spec)


if __name__ == "__main__":
    main()
