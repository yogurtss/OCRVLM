#!/usr/bin/env python3
"""Join the frozen prediction matrix to precomputed label-free neighbor registrations."""

import argparse
import csv
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from register_line_overlap import specification
from score_dataset_metrics import matrix_data
from score_evidence import load_lines
from ocr_mech.config import digest, read, save
from ocr_mech.data.line_overlap import neighbors
from ocr_mech.metrics.line_overlap import analyze

SUITES = {
    "validation": ["hwdb_followup"],
    "test": ["hwdb_test8", "hwdb_passage"],
    "recheck": ["hwdb_recheck"],
    "grid": ["hwdb_grid"],
}
COMPARED = (
    "baseline", "longest_raw", "ctc_only", "cover_lines", "evidence_lines", "isolated_line",
    "center_read", "center_isolated", "center_both", "isolated_retry", "center_prompt",
    "clipped_line", "clipped_both", "ruled_line", "ruled_both", "masked_always",
    "line_prefilter", "filtered_fields", "grid_line", "grid_fields", "spanning_line", "spanning_fields",
)


def load_ink(folder, split, path, inputs):
    meta, ids, excluded = specification(split, path)
    run = folder / split / "run.json"
    info = read(run)
    inputs[str(run)] = digest(run)
    if any(meta[k] != info.get(k) for k in meta):
        raise ValueError("Registration changed")
    size = pq.ParquetFile(path).metadata.num_rows
    needed, results = set(ids), {}
    for i in ids:
        file = run.parent / f"{i:05d}.json"
        record = read(file)
        inputs[str(file)] = digest(file)
        if record["index"] != i:
            raise ValueError("Wrong registration target")
        for item in record["links"].values():
            for field in ("donor", "control"):
                if item[field] not in neighbors(i, size, excluded):
                    raise ValueError("Forbidden or missing neighbor")
                needed.add(item[field])
        results[i] = record["links"]
    column = pq.read_table(path, columns=["text"])["text"]
    return results, {i: column[i].as_py() for i in needed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--split", choices=SUITES, required=True)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs, rows = {}, []
    links, labels = load_ink(args.alignment, args.split, args.source, inputs)
    for suite in SUITES[args.split]:
        for model in args.models:
            batch, methods = matrix_data(args.matrix, model, [suite], args.bench, inputs)
            registered = [v for r in batch for v in links[r["meta"]["row_index"]].values()]
            matched = load_lines(args.matrix, [suite], model, methods, inputs, require_ctc=True)
            if {"center_audit", "window_audit"} <= methods.keys() and "center_both" in matched:
                from ocr_mech.metrics.line_arbitration import arbitrate

                matched.update(arbitrate(args.bench, batch, matched, methods))
            for key in (
                "line_prefilter", "filtered_fields", "grid_line", "grid_fields",
                "spanning_line", "spanning_fields",
            ):
                if key in methods:
                    matched[key] = methods[key]
            systems = {k: matched[k] for k in COMPARED if k in matched}
            if "center_both" not in systems:
                raise ValueError("Expected complete center and field review traces")
            for result in analyze(batch, systems, links, labels):
                rows.append(dict(
                    suite=suite, model=model,
                    median_cos=median(r["cosine"] for r in registered),
                    median_shift=median(r["shifted"] for r in registered), **result,
                ))
    save(args.output.with_suffix(".inputs.json"), inputs)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=dict.fromkeys(k for r in rows for k in r), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
