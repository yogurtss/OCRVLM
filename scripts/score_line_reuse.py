#!/usr/bin/env python3
"""Audit reuse of texts and registered CASIA lines across the local evaluation waves."""

import argparse
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

from evidence_ctc import load_control
from register_line_overlap import specification
from score_dataset_metrics import matrix_data
from score_line_risk import BATCHES
from ocr_mech.config import digest, read, save
from ocr_mech.data.line_overlap import neighbors
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import LOCAL, pixel_hash
from ocr_mech.metrics import line_reuse
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table

SPLITS = {"center": "validation", "transfer": "test", "recheck": "recheck", "grid": "grid"}
DIRECT = {
    "center": (),
    "transfer": ("clipped_line", "clipped_both"),
    "recheck": ("ruled_line", "ruled_both"),
    "grid": ("grid_line", "grid_fields", "spanning_line", "spanning_fields"),
}


def registration(args, name, inputs):
    split = SPLITS[name]
    parent = args.root / "alignment" / split
    source = args.validation if name == "center" else args.test
    meta, indices, exclude = specification(split, source)
    size = pq.ParquetFile(source).metadata.num_rows
    file = parent / "run.json"
    info = read(file)
    if any(info.get(k) != v for k, v in meta.items()):
        raise ValueError(f"Wrong alignment protocol at {parent}")
    inputs[str(file)] = digest(file)
    inputs[str(source)] = meta["source"]
    result = {}
    for i in indices:
        path = parent / f"{i:05d}.json"
        item = read(path)
        if item["index"] != i or i // 80 in exclude:
            raise ValueError("Unexpected registered target")
        inputs[str(path)] = digest(path)
        for link in item["links"].values():
            if not {link["donor"], link["control"]} <= set(neighbors(i, size, exclude)):
                raise ValueError("Out-of-range registration")
        result["validation" if name == "center" else "test", i] = item["links"]
    return result


def manifest(path, inputs, bench):
    inputs[str(path)] = digest(path)
    rows = read_rows(path)
    for row in rows:
        with Image.open(bench / row["image"]) as image:
            value = pixel_hash(image)
        if value != row.get("pixel_sha256", value):
            raise ValueError(f"Changed RGB pixels in {row['sample_id']}")
        row["pixel_sha256"] = value
    return rows


def waves(args, inputs):
    earlier = line_reuse.EarlierLines()
    original = []
    for suite in LOCAL:
        path = args.bench / "public_mini" / (suite + ".jsonl")
        original.extend(manifest(path, inputs, args.bench))
    earlier.include(original, {})
    for wave in SPLITS:
        name, suites = BATCHES[wave]
        path = Path("configs/datasets") / f"{name}.lock.json"
        inputs[str(path)] = digest(path)
        expected = read(path)["manifests"]
        if set(expected) != set(suites):
            raise ValueError(f"Suite list has changed for {name}")
        registered = registration(args, wave, inputs)
        current = []
        for suite in suites:
            source = args.bench / "evidence_lines" / (suite + ".jsonl")
            if digest(source) != expected[suite]:
                raise ValueError("Manifest does not match the original lock")
            rows = manifest(source, inputs, args.bench)
            fields = earlier.scan(rows, registered)
            yield wave, suite, rows, fields
            current.extend(rows)
        coverage = {
            (r["split"], r["meta"]["row_index"]) for r in current if r["source"] == "casia_hwdb2"
        }
        if coverage != set(registered):
            raise ValueError("Wrong registration coverage")
        earlier.include(current, registered)
        if wave == args.through:
            break


def score(args, wave, suite, rows, details, inputs):
    matrix = args.root / wave
    pp6 = load_control(matrix / suite, inputs)
    one_read = () if args.early else ("line_prefilter", "filtered_fields")
    methods = ("baseline", "cover_lines", "ctc_only", *one_read, *DIRECT[wave])
    contrast = [("baseline", key, key != "baseline") for key in methods]
    ids = {r["sample_id"] for r in rows}
    expected = args.bench / "evidence_lines" / (suite + ".jsonl")
    if digest(matrix / suite / "manifest.jsonl") != digest(expected):
        raise ValueError("Scored rows differ from reuse audit")
    for model in MODELS:
        _, records = matrix_data(matrix, model, [suite], args.bench, inputs)
        records = dict(records, ctc_only=pp6)
        if any(not records.get(k) or set(records[k]) != ids for k in methods):
            raise ValueError(f"Missing direct readings for {suite}/{model}")
        selected = {key: records[key] for key in methods}
        for part, group in line_reuse.subsets(rows, details):
            for result in measure(group, selected, matrix_pair, contrast):
                yield dict(batch=wave, suite=suite, part=part, model=model, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--through", choices=SPLITS, default="grid")
    parser.add_argument("--scores", type=Path, help="Optional, requires all direct outputs")
    parser.add_argument("--early", action="store_true", help="Exclude the two single-read variants")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {"driver": digest(__file__), "metrics": digest(line_reuse.__file__)}
    if args.output.resolve() == (args.scores and args.scores.resolve()):
        parser.error("Choose distinct names for the audit and the score table")
    records = list(waves(args, inputs))
    summary = [
        dict(batch=w, suite=s, **line_reuse.audit(rows, fields))
        for w, s, rows, fields in records
    ]
    print(write_table(summary, args.output), "reuse audits")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
    if args.scores:
        for_score = (
            obs for wave, suite, rows, details in records
            for obs in score(args, wave, suite, rows, details, inputs)
        )
        print(write_table(for_score, args.scores), "paired scores")
        save(args.scores.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.scores)))


if __name__ == "__main__":
    main()
