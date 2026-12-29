#!/usr/bin/env python3
"""Compare device-specific PP6 punctuation decisions while preserving every OCR result."""

import argparse
import math
from pathlib import Path
import unicodedata

from review_line_fields import input_hashes, load_review
from score_evidence import DEFAULT_MODELS
from ocr_mech.config import digest, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics.dataset_scores import line_counts
from ocr_mech.report.evidence_tables import write_table


def summarize(rows, cpu, cuda, threshold):
    ids = [r["sample_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(cpu) or set(ids) != set(cuda):
        raise ValueError("Field comparison needs two complete sets of readings")
    gains = []
    for k in ids:
        if "width_gain" in cpu[k] and "width_gain" in cuda[k]:
            u, v = cpu[k]["width_gain"], cuda[k]["width_gain"]
            if not math.isfinite(u) or not math.isfinite(v):
                raise ValueError("Nonfinite width evidence")
            gains.append((u, v))
    flips = [t for t in gains if (t[0] > threshold) != (t[1] > threshold)]
    diffs = [
        (cpu[k]["pred"], cuda[k]["pred"]) for k in ids if cpu[k]["pred"] != cuda[k]["pred"]
    ]

    def misses(predictions):
        return sum(line_counts(r["gt"], predictions[r["sample_id"]]["pred"])[2] for r in rows)

    return dict(
        n=len(rows), chars=sum(len(r["gt"]) for r in rows),
        cpu_edits=misses(cpu), cuda_edits=misses(cuda),
        cpu_scored=sum("width_gain" in cpu[k] for k in ids),
        cuda_scored=sum("width_gain" in cuda[k] for k in ids),
        cpu_aux_drift=sum(cpu[k].get("reason") == "auxiliary_drift" for k in ids),
        cuda_aux_drift=sum(cuda[k].get("reason") == "auxiliary_drift" for k in ids),
        both_scored=len(gains), max_abs_diff=max((abs(u - v) for u, v in gains), default=None),
        threshold=threshold, crossed=len(flips),
        flip_cpu=flips[0][0] if len(flips) == 1 else None,
        flip_cuda=flips[0][1] if len(flips) == 1 else None,
        changed=len(diffs),
        changed_body=sum(letters(x) != letters(y) for x, y in diffs),
        same_nfkc=sum(
            unicodedata.normalize("NFKC", x) == unicodedata.normalize("NFKC", y) for x, y in diffs
        ),
    )


def compare(args, inputs):
    for suite in args.suites:
        folder = args.matrix / suite
        manifest = folder / "manifest.jsonl"
        inputs[str(manifest)] = digest(manifest)
        rows = read_rows(manifest)
        for name in args.models:
            base = folder / name
            margin = input_hashes(base, "evidence_lines")["width_margin"]
            cpu = load_review(base, "evidence_lines", inputs, "cpu")
            cuda = load_review(base, "evidence_lines", inputs, "cuda")
            if not cpu or not cuda:
                raise ValueError(f"Need independent CPU and CUDA reviews for {suite}/{name}")
            yield dict(suite=suite, model=name, **summarize(rows, cpu, cuda, margin))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {"driver": digest(__file__)}
    print(write_table(compare(args, inputs), args.output), "device comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
