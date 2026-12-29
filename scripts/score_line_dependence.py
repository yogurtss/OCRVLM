#!/usr/bin/env python3
"""Stress-test error reductions on matched lines with repeated target passages."""

import argparse
import csv
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, limit_union, load_lines
from score_line_arbitration import ROOT, SOURCES
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import line_dependence as metrics
from ocr_mech.metrics.line_arbitration import arbitrate


def comparisons(systems):
    for method in (
        "ctc_only",
        "cover_lines",
        "isolated_line",
        "isolated_checked",
        "center_read",
        "clipped_line",
        "clipped_both",
        "ruled_line",
        "ruled_both",
        "line_prefilter",
        "filtered_fields",
    ):
        if method not in systems:
            if method in {"line_prefilter", "filtered_fields"}:
                continue
            raise ValueError(f"Incomplete predictions for {method}")
        yield "baseline", method
        if method not in {"cover_lines", "ctc_only"}:
            yield "cover_lines", method
    for one, two in (
        ("clipped_line", "clipped_both"),
        ("ruled_line", "ruled_both"),
        ("ruled_both", "filtered_fields"),
        ("line_prefilter", "filtered_fields"),
        ("ctc_only", "clipped_both"),
        ("ctc_only", "filtered_fields"),
        ("center_read", "clipped_line"),
    ):
        if two in systems:
            yield one, two


def evaluate(args, inputs):
    for batch in args.batches:
        matrix = args.root / batch
        source, suites = SOURCES[batch]
        lock = ROOT / "configs/datasets" / (source + ".lock.json")
        inputs[str(lock)] = digest(lock)
        expected = read(lock)["manifests"]
        for suite in suites:
            print(batch, suite, flush=True)
            path = matrix / suite / "manifest.jsonl"
            if digest(path) != expected[suite]:
                raise ValueError(f"Not the locked set for {suite}")
            excluded = limit_union(matrix, DEFAULT_MODELS, [suite], inputs)
            shared = None
            for model in DEFAULT_MODELS:
                result = matrix_data(matrix, model, [suite], args.bench, inputs)
                if not result:
                    raise ValueError(f"No predictions for {suite} {model}")
                rows, methods = result
                systems = load_lines(matrix, [suite], model, methods, inputs, require_ctc=True)
                systems.update(arbitrate(args.bench, rows, systems, methods))
                for name in ("line_prefilter", "filtered_fields"):
                    if name in methods:
                        systems[name] = methods[name]
                pairs = list(comparisons(systems))
                if shared is not None and shared != pairs:
                    raise ValueError(f"Mismatch in evaluated methods for {suite}")
                shared = pairs
                uncapped = [r for r in rows if r["sample_id"] not in excluded]
                subsets = [("all", rows)]
                if excluded:
                    subsets.append(("uncapped", uncapped))
                for part, data in subsets:
                    for item in metrics.evaluate_lines(data, systems, pairs):
                        yield dict(batch=batch, suite=suite, subset=part, model=model, **item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("runs/evidence"), type=Path)
    p.add_argument("--bench", default=Path("data/benchmarks"), type=Path)
    p.add_argument("--batches", choices=SOURCES, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {str(path): digest(path) for path in (metrics.__file__, __file__)}
    results = list(evaluate(args, inputs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as handle:
        fields = list(dict.fromkeys(k for row in results for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print("Sensitivity checks", len(results))


if __name__ == "__main__":
    main()
