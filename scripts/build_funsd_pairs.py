#!/usr/bin/env python3
"""Select one numeric and one alphabetic crop per official FUNSD test page."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.config import digest
from ocr_mech.data.server import write_rows

SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"


def select_fields(words, page):
    numeric, simple = [], []
    for w in words:
        label = w["text"]
        x, y, r, b = w["box"]
        if (
            b - y >= 10
            and len(re.findall("[0-9]", label)) >= 5
            and re.fullmatch(r"[0-9A-Za-z.:$,%()/#-]{5,18}", label)
        ):
            numeric.append(w)
        if b - y >= 14 and re.fullmatch("[A-Za-z]{4,9}", label):
            simple.append(w)
    if not numeric or not simple:
        raise ValueError(f"Missing a paired field on {page}")

    def priority(w):
        x, y, r, b = w["box"]
        return (r - x <= b - y, -(b - y), y, x)

    # Prefer in-document fields to page-number stamps, then tall horizontal words.
    target = min(numeric, key=lambda w: (w["text"] in page, priority(w)))
    return {"target": target, "simple": min(simple, key=priority)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    ap.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    args = ap.parse_args()
    if digest(args.zip) != SHA256:
        raise ValueError("Expected https://guillaumejaume.github.io/FUNSD/dataset.zip")
    dest = args.bench_root / "funsd_pairs"
    (dest / "crops").mkdir(parents=True, exist_ok=True)
    rows = []
    prefix = "dataset/testing_data/"
    with ZipFile(args.zip) as z:
        files = sorted(
            f for f in z.namelist() if f.startswith(prefix + "annotations/") and f.endswith(".json")
        )
        for file in files:
            page = Path(file).stem
            words = [w for e in json.loads(z.read(file))["form"] for w in e["words"]]
            with Image.open(io.BytesIO(z.read(prefix + "images/" + page + ".png"))) as image:
                for tier, field in select_fields(words, page).items():
                    sid = f"funsd_{page}_{tier}"
                    x, y, r, b = field["box"]
                    bbox = [
                        max(0, x - 2),
                        max(0, y - 2),
                        min(r + 2, image.width),
                        min(b + 2, image.height),
                    ]
                    path = dest / "crops" / (sid + ".png")
                    crop = image.crop(bbox).convert("RGB")
                    crop.save(path)
                    rows.append(
                        dict(
                            sample_id=sid,
                            source="funsd_word",
                            task="text",
                            tier=tier,
                            split="test",
                            prompt="OCR:",
                            lang="en",
                            spans=[],
                            stratum="numbers" if tier == "target" else "simple",
                            group_id="funsd_" + page.split("_")[0],
                            quadrant="Q3_degraded_normal",
                            gt=field["text"],
                            image=str(path.relative_to(args.bench_root)),
                            pixel_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                            meta={"parent_page": page, "bbox": bbox},
                        )
                    )
    if len({r["group_id"] for r in rows}) != 50 or len({r["pixel_sha256"] for r in rows}) != 100:
        raise ValueError("Expected 50 distinct pages with 100 distinct crops")
    write_rows(dest / "test.jsonl", rows)
    print("FUNSD pairs:", len(rows) // 2, digest(dest / "test.jsonl"))


if __name__ == "__main__":
    main()
