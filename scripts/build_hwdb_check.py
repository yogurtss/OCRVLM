#!/usr/bin/env python3
"""One mixed and one Han-only line per sampled CASIA-HWDB2 test-file block."""

import argparse
import io
import os
import re
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocr_mech.config import digest
from ocr_mech.data.server import validate_manifest, write_rows

REVISION = "2974a15ceab0657047a28d2a71b76bd7544d4663"
SHA256 = "5ebead0104bc49952468ac98a65f6852c7a27b13fbb2c0603e79ded73610d02a"
URL = (
    f"https://huggingface.co/datasets/Teklia/CASIA-HWDB2-line/resolve/{REVISION}/data/test.parquet"
)


def stratum(text):
    if re.fullmatch("[一-龥]{12,32}", text):
        return "simple"
    if (
        12 <= len(text) <= 32
        and len(re.findall("[一-龥]", text)) >= 6
        and len(re.findall("[a-zA-Z0-9]", text)) >= 2
        and not re.search(r"[□\s#@�]", text)
    ):
        return "target"


def pairs(texts, n=64, block=80):
    """Stratify on transcription only. A file block is not a known writer identity."""

    def rank(value):
        return sha256(f"20261226/hwdb/{value}".encode()).digest()

    choices = defaultdict(lambda: defaultdict(list))
    for i, text in enumerate(texts):
        tier = stratum(text)
        if tier:
            choices[i // block][tier].append(i)
    used = set()
    indices = {}
    for key in sorted(choices, key=rank):
        batch = choices[key]
        clean = [i for i in batch["simple"] if texts[i] not in used]
        mixed = [i for i in batch["target"] if texts[i] not in used]
        if not clean or not mixed:
            continue
        i = min(clean, key=rank)
        j = min(mixed, key=lambda j: (abs(len(texts[i]) - len(texts[j])), rank(j)))
        for idx in (i, j):
            indices[idx] = key
            used.add(texts[idx])
        if len(indices) == 2 * n:
            return indices
    raise ValueError("Too few distinct, paired source blocks")


def repeat_pairs(texts, previous, n=48, block=80):
    """An extra domain check on unused file blocks. Allow normal punctuation."""

    def rank(x):
        return sha256(f"20261226/repeat/{x}".encode()).digest()

    excluded = set(previous.values())
    used = {texts[i] for i in previous}
    chosen = {}
    available = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(texts):
        key = i // block
        if key in excluded or s in used:
            continue
        if stratum(s) == "target":
            available[key]["mixed"].append(i)
        elif re.fullmatch("[一-龥，。！？、“”‘’：；,.?!:;]{12,32}", s):
            available[key]["plain"].append(i)
    for key in sorted(available, key=rank):
        two = available[key]
        plain = [i for i in two["plain"] if texts[i] not in used]
        mixed = [i for i in two["mixed"] if texts[i] not in used]
        if not plain or not mixed:
            continue
        j = min(mixed, key=rank)
        i = min(plain, key=lambda i: (abs(len(texts[j]) - len(texts[i])), rank(i)))
        for idx in (i, j):
            chosen[idx] = key
            used.add(texts[idx])
        if len(chosen) == 2 * n:
            return chosen
    raise ValueError("Not enough unused blocks")


def remaining_blocks(texts, previous, per_tier=4, block=80):
    """Take up to four ordinary lines and four mixed lines per unused file block."""
    used = {texts[i] for i in previous}
    omitted = set(previous.values())
    bins = defaultdict(list)
    for i, s in enumerate(texts):
        if i // block in omitted or s in used:
            continue
        if stratum(s) == "target":
            bins[i // block, "target"].append(i)
        elif re.fullmatch("[一-龥，。！？、“”‘’：；,.?!:;]{12,32}", s):
            bins[i // block, "simple"].append(i)
    result = {}
    for (key, _), candidates in sorted(bins.items()):
        count = 0
        for i in sorted(candidates, key=lambda i: sha256(f"20261226/extent/{i}".encode()).digest()):
            if texts[i] in used:
                continue
            result[i] = key
            count += 1
            used.add(texts[i])
            if count == per_tier:
                break
    if not result:
        raise ValueError("No eligible lines remain in unused file blocks")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument(
        "--bench-root", type=Path, default=os.environ.get("OCR_BENCH_ROOT", "data/benchmarks")
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--with-repeat", action="store_true")
    parser.add_argument("--with-extent", action="store_true")
    args = parser.parse_args()
    root = args.bench_root
    source = args.parquet or root / "raw/CASIA-HWDB2-line/test.parquet"
    if not source.is_file() and args.download:
        source.parent.mkdir(parents=True, exist_ok=True)
        tmp = source.with_suffix(".part")
        with urlopen(URL, timeout=180) as stream, tmp.open("wb") as f:
            while chunk := stream.read(2**20):
                f.write(chunk)
        if digest(tmp) != SHA256:
            raise ValueError("Incomplete HWDB file")
        tmp.replace(source)
    if digest(source) != SHA256:
        raise ValueError("Expected pinned CASIA-HWDB2-line test parquet")
    labels = pq.read_table(source, columns=["text"])["text"].to_pylist()
    indices = pairs(labels)
    first = set(indices)
    if args.with_repeat or args.with_extent:
        indices.update(repeat_pairs(labels, indices))
    extra_ids = set(indices) - first
    if args.with_extent:
        indices.update(remaining_blocks(labels, indices))
    dest = root / "public_mini/hwdb"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    offset = 0
    for batch in pq.ParquetFile(source).iter_batches(128, columns=["image"]):
        for i in range(offset, offset + len(batch)):
            if i not in indices:
                continue
            sid = f"hwdb_{i:05}"
            image = dest / (sid + ".png")
            with Image.open(io.BytesIO(batch.column(0)[i - offset].as_py()["bytes"])) as raw:
                rgb = raw.convert("RGB")
                pixels = sha256(rgb.tobytes()).hexdigest()
                rgb.save(image)
            tier = stratum(labels[i]) or "simple"
            rows.append(
                dict(
                    sample_id=sid,
                    source="casia_hwdb2",
                    task="text",
                    tier=tier,
                    stratum=("han_only" if i in first else "han_with_punctuation")
                    if tier == "simple"
                    else "mixed",
                    prompt="OCR:",
                    lang="zh",
                    group_id=f"hwdb_block_{indices[i]:03}",
                    spans=[],
                    gt=labels[i],
                    quadrant="Q3_degraded_normal",
                    granularity="line",
                    split="test",
                    image=str(image.relative_to(root)),
                    pixel_sha256=pixels,
                    meta=dict(row_index=i, grouping="file_block_80"),
                )
            )
        offset += len(batch)
    if len({r["pixel_sha256"] for r in rows}) != len(indices):
        raise ValueError("Missing or duplicated HWDB images")
    manifest = dest.parent / "hwdb_check.jsonl"
    write_rows(manifest, [r for r in rows if r["meta"]["row_index"] in first])
    validate_manifest(manifest, root, [])
    print("hwdb_check", len(first), digest(manifest))
    if args.with_repeat or args.with_extent:
        extra = dest.parent / "hwdb_repeat.jsonl"
        write_rows(extra, [r for r in rows if r["meta"]["row_index"] in extra_ids])
        validate_manifest(extra, root, [manifest])
        print("hwdb_repeat", len(extra_ids), digest(extra))
        if args.with_extent:
            final = dest.parent / "hwdb_extent.jsonl"
            ids = set(indices) - first - extra_ids
            write_rows(final, [r for r in rows if r["meta"]["row_index"] in ids])
            validate_manifest(final, root, [manifest, extra])
            print("hwdb_extent", len(ids), digest(final))


if __name__ == "__main__":
    main()
