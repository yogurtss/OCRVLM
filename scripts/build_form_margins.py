#!/usr/bin/env python3
"""Generate every paired field in the 50 FUNSD test pages from the pinned local archive."""

import argparse
import io
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from ocr_mech.config import digest
from ocr_mech.data.form_margins import CONDITIONS, MARGIN, line_rows
from ocr_mech.data.server import write_rows

SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/form_margins.lock.json"


def build(path, root):
    if digest(path) != SHA256:
        raise ValueError("Expected https://guillaumejaume.github.io/FUNSD/dataset.zip")
    prefix = "dataset/testing_data/"
    rows = []
    with ZipFile(path) as z:
        files = sorted(
            n for n in z.namelist() if n.startswith(prefix + "annotations/") and n.endswith(".json")
        )
        if len(files) != 50:
            raise ValueError("Wrong FUNSD test split")
        for file in files:
            page = Path(file).stem
            form = json.loads(z.read(file))["form"]
            with Image.open(io.BytesIO(z.read(f"{prefix}images/{page}.png"))) as image:
                rows.extend(line_rows(form, image, page, root))
    split = {
        "form_lines": [r for r in rows if r["tier"] == "wide"],
        "form_controls": [r for r in rows if r["tier"] != "wide"],
    }
    main = split["form_lines"]
    if len(set(r["sample_id"] for r in rows)) != len(rows) or len(rows) != len(main) * len(
        CONDITIONS
    ):
        raise ValueError("Unpaired condition")
    if len(set(r["pixel_sha256"] for r in main)) != len(main):
        raise ValueError("Repeated field")
    result = dict(source_sha256=SHA256, margin=MARGIN, frozen={})
    for name, group in split.items():
        manifest = root / "form_margins" / (name + ".jsonl")
        write_rows(manifest, group)
        result["frozen"][name] = dict(
            n=len(group),
            groups=len({r["group_id"] for r in group}),
            counts=dict(Counter(r["stratum"] for r in group)),
            sha256=digest(manifest),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    parser.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = build(args.zip, args.bench_root)
    if args.freeze:
        with LOCK.open("x") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
    elif result != json.loads(LOCK.read_text()):
        raise ValueError("Unexpected FUNSD crops")
    print(result)


if __name__ == "__main__":
    main()
