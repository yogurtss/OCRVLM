#!/usr/bin/env python3
"""Keep shared images paired and quantify group risk for fixed, direct generations."""

import argparse
from pathlib import Path

from evidence_ctc import load_control
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS
from score_line_arbitration import ROOT, SOURCES
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import line_risk
from ocr_mech.report.evidence_tables import write_table

BATCHES = dict(SOURCES, grid=("grid_check", ("hwdb_grid", "vis_grid")))


def contrasts(batch):
    if batch == "grid":
        for prefix in ("grid", "spanning"):
            line, joint = prefix + "_line", prefix + "_fields"
            yield "baseline", line
            yield "line_prefilter", line
            yield line, joint
            yield "ctc_only", joint
            yield "cover_lines", joint
        return
    yield "baseline", "line_prefilter"
    yield "line_prefilter", "filtered_fields"
    yield "ctc_only", "filtered_fields"
    yield "cover_lines", "filtered_fields"
    if batch in ("transfer", "recheck"):
        prefix = "clipped" if batch == "transfer" else "ruled"
        yield "baseline", prefix + "_line"
        yield prefix + "_line", prefix + "_both"


def observations(args, inputs):
    name, suites = BATCHES[args.batch]
    matrix = args.root / args.batch
    lock = ROOT / f"configs/datasets/{name}.lock.json"
    inputs[str(lock)] = digest(lock)
    references = read(lock)["manifests"]
    for suite in suites:
        manifest = matrix / suite / "manifest.jsonl"
        if digest(manifest) != references[suite]:
            raise ValueError(f"Divergent input manifest {suite}")
        pp6 = load_control(matrix / suite, inputs)
        if not pp6:
            raise ValueError(f"Missing PP6 control {suite}")
        tables = {}
        shared = None
        for model in DEFAULT_MODELS:
            data = matrix_data(matrix, model, [suite], args.bench, inputs)
            if not data:
                raise ValueError(f"Missing complete group {suite}/{model}")
            rows, systems = data
            if shared is not None and shared != rows:
                raise ValueError("Rows differ between models")
            shared = rows
            tables[model] = dict(systems, ctc_only=pp6)
        for row in line_risk.evaluate(shared, tables, list(contrasts(args.batch))):
            yield dict(batch=args.batch, suite=suite, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", choices=BATCHES, required=True)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {"metric": digest(line_risk.__file__), "design": digest(__file__)}
    records = list(observations(args, inputs))
    print(write_table(line_risk.adjusted(records), args.output), "group comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
