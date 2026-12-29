#!/usr/bin/env python3
"""Measure overlap independently of the recognized strings in the inspected crop."""

from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

from score_line_overlap import SUITES, load_ink
from score_public_mini import paired
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.metrics.ink_visibility import stratify, visibility
from ocr_mech.metrics.line_overlap import order
from ocr_mech.report.evidence_tables import MODELS, write_table


def payloads(path, indices):
    data = {}
    offset = 0
    for part in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["image.bytes"]):
        for i in range(offset, offset + len(part)):
            if i in indices:
                data[i] = part.column(0)[i - offset].as_py()["bytes"]
        offset += len(part)
    if set(data) != indices:
        raise ValueError("Missing image in registration source")
    return data


def cases(args, inputs):
    links, labels = load_ink(args.alignment, args.split, args.source, inputs)
    inputs[str(args.source)] = digest(args.source)
    donors = {link["donor"] for pairs in links.values() for link in pairs.values()}
    raw = payloads(args.source, donors | {i for i, v in links.items() if v})
    covered = set()
    result = defaultdict(list)
    for suite in SUITES[args.split]:
        path = args.matrix / suite
        manifest = path / "manifest.jsonl"
        inputs[str(manifest)] = digest(manifest)
        rows = read_rows(manifest)
        outputs = {}
        for model in MODELS:
            spec = path / model / "run.json"
            inputs[str(spec)] = digest(spec)
            if read(spec)["manifest_sha256"] != inputs[str(manifest)]:
                raise ValueError("Mismatched line manifest")
            for name in args.methods:
                trace = path / model / (name + ".jsonl")
                inputs[str(trace)] = digest(trace)
                outputs[name, model] = paired(trace, rows)
        for r in rows:
            index = r["meta"]["row_index"]
            if index in covered or index not in links or labels[index] != r["gt"]:
                raise ValueError("Misaligned source row")
            covered.add(index)
            if not links[index]:
                continue
            with Image.open(io.BytesIO(raw[index])) as target:
                shape = target.height, target.width
                if pixel_hash(target) != r["pixel_sha256"]:
                    raise ValueError("Registered image does not match original")
            for side, pair in links[index].items():
                with Image.open(io.BytesIO(raw[pair["donor"]])) as source:
                    image = source.convert("L")
                exposure = {
                    (margin, weight): fraction
                    for margin in (0.20, 0.35)
                    for weight, fraction in visibility(image, shape, pair["affine"], margin).items()
                }
                for name in args.methods:
                    systems = {}
                    for model in MODELS:
                        text = outputs[name, model][r["sample_id"]]["pred"]
                        systems[model] = order(
                            text, r["gt"], labels[pair["donor"]], labels[pair["control"]], side
                        )
                    for threshold in range(1, len(MODELS) + 1):
                        systems[f"at_least_{threshold}"] = {
                            k: sum(systems[m][k] for m in MODELS) >= threshold
                            for k in ("target", "donor", "control")
                        }
                    for (margin, unit), value in exposure.items():
                        for key, features in systems.items():
                            result[suite, name, margin, unit, key].append(
                                dict(group=r["group_id"], value=value, **features)
                            )
    if covered != set(links):
        raise ValueError("Uninspected registered rows")
    for (suite, name, margin, unit, key), rows in result.items():
        for item in stratify(rows):
            yield dict(suite=suite, method=name, margin=margin, unit=unit, model=key, **item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--matrix", required=True, type=Path)
    p.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    p.add_argument("--split", required=True, choices=SUITES)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["baseline", "line_prefilter"],
        choices=["baseline", "line_prefilter", "filtered_fields", "cover_lines", "center_prompt"],
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if len(set(args.methods)) != len(args.methods):
        p.error("Repeated method")
    inputs = {}
    print(write_table(cases(args, inputs), args.output), "groups")
    save(args.output.with_suffix(".inputs.json"), inputs)
