#!/usr/bin/env python3
"""Measure how much comma code-point conventions can change line OCR rankings."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image

from evidence_ctc import load_control
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, SETS, load_lines

from ocr_mech.config import digest, save
from ocr_mech.data.server import read_rows
from ocr_mech.metrics import comma_width as style
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure


def unlabelled(matrix, suites, bench, inputs):
    pictures = {}
    for name in suites:
        folder = matrix / name
        reads = load_control(folder, inputs)
        manifest = folder / "manifest.jsonl"
        inputs[str(manifest)] = digest(manifest)
        rows = read_rows(manifest)
        if not reads or set(reads) != {r["sample_id"] for r in rows}:
            raise ValueError("Missing auxiliary readings")
        for item in rows:
            k = item["sample_id"]
            with Image.open(bench / item["image"]) as f:
                image = f.convert("RGB")
            fingerprint = sha256(image.tobytes()).hexdigest()
            if fingerprint != item.get("pixel_sha256", fingerprint) or k in pictures:
                raise ValueError("Changed or repeated image")
            pictures[k] = (fingerprint, style.descriptor(image), style.vote(reads[k]["pred"]))
    return pictures


def format_votes(args, suites, gallery, inputs):
    items = unlabelled(args.matrix, suites, args.bench, inputs)
    if "hwdb_passage" in suites:
        items.update(unlabelled(args.matrix, ["vis_transfer"], args.bench, inputs))
    if set(items) & set(gallery) or {v[0] for v in gallery.values()} & {
        v[0] for v in items.values()
    }:
        raise ValueError("Calibration and target images must be disjoint")
    _, features, votes = zip(*sorted(gallery.values(), key=lambda v: v[0]), strict=True)
    _, x, y = zip(*items.values(), strict=True)
    return {
        k: dict(ascii=1, wide=-1, current=v, mixed_batch=m, **fixed)
        for k, v, m, fixed in zip(
            items,
            y,
            style.leave_one_out(list(y)),
            style.gallery_votes(features, votes, x),
            strict=True,
        )
    }


def run(args, inputs):
    suites = [name for part in ("lines_726", "lines_183", "vis_cover") for name in SETS[part]]
    gallery = unlabelled(args.calibration, suites, args.bench, inputs)
    if len(gallery) != 1101:
        raise ValueError("Wrong calibration set size")
    for cohort in args.cohorts:
        suites = SETS[cohort]
        votes = format_votes(args, suites, gallery, inputs)
        for suite in suites:
            keys = [r["sample_id"] for r in read_rows(args.matrix / suite / "manifest.jsonl")]
            one = style.leave_one_out([votes[k]["current"] for k in keys])
            for key, value in zip(keys, one, strict=True):
                votes[key]["separate_batch"] = value
            policies = list(votes[keys[0]])
            counts = {
                name: {
                    label: sum(votes[k][name] == v for k in keys)
                    for label, v in (("chosen_ascii", 1), ("chosen_wide", -1), ("abstain", 0))
                }
                for name in policies
            }
            for model in args.models:
                rows, raw = matrix_data(args.matrix, model, [suite], args.bench, inputs)
                methods = load_lines(args.matrix, [suite], model, raw, inputs, require_ctc=True)
                for stem in ("baseline", "center_isolated", "center_both"):
                    before = methods[stem]
                    systems = {stem: before}
                    for name in policies:
                        systems[name] = {
                            k: dict(pred=style.comma_width(base["pred"], votes[k][name]))
                            for k, base in before.items()
                        }
                    comparisons = [(stem, name, True) for name in systems]
                    for r in measure(rows, systems, matrix_pair, comparisons):
                        name = r["method"]
                        yield dict(
                            cohort=cohort, suite=suite, model=model, **counts.get(name, {}), **r
                        )
                print(model, suite, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=Path("runs/evidence/center"))
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument(
        "--cohorts", nargs="+", choices=("followup", "transfer", "hwdb_passage"), required=True
    )
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {}
    records = list(run(args, inputs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as out:
        keys = dict.fromkeys(k for record in records for k in record)
        writer = csv.DictWriter(out, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            calibration=1101,
            metric=digest(style.__file__),
            seed=20261227,
            bootstrap=dict(seed=20261226, draws=10000, unit="group_id", conditional_on_votes=True),
            output_sha256=digest(args.output),
        ),
    )


if __name__ == "__main__":
    main()
