#!/usr/bin/env python3
"""Score paired FUNSD crops. The five view controls share each target with the wide line."""

import argparse
import csv
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, load_lines

from ocr_mech.config import read, save
from ocr_mech.metrics.form_margins import evaluate, pair_rows

LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/form_margins.lock.json"


def score(args, model, inputs):
    control = "form_controls"
    main = "form_lines"
    expected = read(LOCK)["frozen"]
    pairs = []
    spec = []
    for suite in (control, main):
        pair = matrix_data(args.matrix, model, [suite], args.bench, inputs)
        if pair is None:
            raise ValueError(f"Missing {model} {suite}")
        run = read(args.matrix / suite / model / "run.json")
        if run["manifest_sha256"] != expected[suite]["sha256"]:
            raise ValueError(f"Unexpected form manifest {suite}")
        spec.append([run.get(k) for k in ("model", "runtime", "local_weights", "seed")])
        pairs.append(pair)
    if spec[0] != spec[1]:
        raise ValueError("Runtime or weights differ in view controls")
    (extra, controls), (rows, records) = pairs
    systems = load_lines(args.matrix, [main], model, records, inputs)
    for key in ("center_isolated", "center_prompt", "horizontal_length", "isolated_line"):
        if key not in systems:
            raise ValueError(f"Missing {key}")
    systems.update(pair_rows(rows, extra, controls["baseline"]))
    for category in ("all", "neighbor", "partial", "clear"):
        subset = [r for r in rows if r["stratum"] == category or category == "all"]
        for result in evaluate(subset, systems):
            yield dict(model=model, stratum=category, **result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = ap.parse_args()
    inputs = {}
    summary = [r for model in args.models for r in score(args, model, inputs)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(summary), "rows written")


if __name__ == "__main__":
    main()
