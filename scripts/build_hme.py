#!/usr/bin/env python3
"""Recover the real HME100k handwriting subset of the public OCRBench test split."""

import argparse
import io
import os
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_mech.config import digest
from ocr_mech.data.server import validate_manifest, write_rows
from ocr_mech.metrics.public_mini import formula_tokens

REVISION = "92a54bd1384387c178d5a07140a2d85e0a3d12e1"
SHA256 = "d9cc9f488e5310143d8d89956c19d0bdfd71e7089025da5202643f73720df7f5"
URL = f"https://huggingface.co/datasets/echo840/OCRBench/resolve/{REVISION}/data/test-00000-of-00001.parquet"


def strata(gt):
    tokens = formula_tokens(gt)
    if len(tokens) >= 12 and {"_", "^", r"\sqrt", r"\frac"} & set(tokens):
        return "target", "scope"
    # Controls are shorter or linear. Do not infer whether a model reads them correctly.
    return "simple", "short_or_linear"


def select(rows):
    def rank(row):
        return sha256(f"20261226/hme/{row['sample_id']}".encode()).digest()

    if len(rows) != 100 or any(
        len({r[k] for r in rows}) != len(rows) for k in ("sample_id", "pixel_sha256", "group_id")
    ):
        raise ValueError("Expected 100 distinct images, expressions and IDs")
    splits = {"hme_dev": [], "hme_check": []}
    for tier, n in (("target", 16), ("simple", 9)):
        batch = sorted([r for r in rows if r["tier"] == tier], key=rank)
        if len(batch) != n * 4:
            raise ValueError("Unexpected source or strata distribution")
        splits["hme_dev"].extend(batch[:n])
        splits["hme_check"].extend(batch[n:])
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--bench-root", type=Path, default=os.environ.get("OCR_BENCH_ROOT", "data/benchmarks")
    )
    args = parser.parse_args()
    root = args.bench_root
    source = args.parquet or root / "raw/OCRBench/test.parquet"
    if not source.exists() and args.download:
        source.parent.mkdir(parents=True, exist_ok=True)
        tmp = source.with_suffix(".part")
        with urlopen(URL, timeout=180) as stream, tmp.open("wb") as f:
            while block := stream.read(2**20):
                f.write(block)
        if digest(tmp) != SHA256:
            raise ValueError("Incomplete or different OCRBench download")
        tmp.replace(source)
    if digest(source) != SHA256:
        raise ValueError("Expected pinned OCRBench parquet")
    dest = root / "public_mini"
    crops = dest / "hme"
    crops.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, r in enumerate(pq.read_table(source).to_pylist()):
        if r["dataset"] != "HME100k":
            continue
        sid = f"ocrbench_hme_{i:04}"
        path = crops / (sid + ".png")
        with Image.open(io.BytesIO(r["image"]["bytes"])) as raw:
            im = raw.convert("RGB")
            pixels = sha256(im.tobytes()).hexdigest()
            im.save(path)
        refs = [v.strip() for v in r["answer"]]
        gt = refs[0]
        tier, kind = strata(gt)
        signature = sha256(" ".join(formula_tokens(gt)).encode()).hexdigest()
        rows.append(
            dict(
                sample_id=sid,
                source="ocrbench_hme",
                task="formula",
                tier=tier,
                prompt="Formula Recognition:",
                lang="math",
                spans=[],
                stratum=kind,
                group_id="hme_expr_" + signature,
                quadrant="Q3_degraded_normal",
                gt=gt,
                image=str(path.relative_to(root)),
                pixel_sha256=pixels,
                meta=dict(source_index=i, alternatives=refs[1:], degradation="handwriting"),
            )
        )
    done = []
    for name, batch in select(rows).items():
        manifest = dest / (name + ".jsonl")
        write_rows(manifest, [dict(r, split=name) for r in batch])
        validate_manifest(manifest, root, done)
        done.append(manifest)
        print(name, len(batch), digest(manifest))


if __name__ == "__main__":
    main()
