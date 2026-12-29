#!/usr/bin/env python3
"""How many OCR edits cannot be recovered by cutting the two ends of the original read?"""

import argparse
from pathlib import Path

from evidence_ctc import load_control
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS
from score_line_arbitration import ROOT
from score_line_risk import BATCHES
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics import best_substring
from ocr_mech.report.evidence_tables import write_table

MAIN = ("baseline", "longest_raw", "cover_lines", "ctc_only")
FILTERS = ("line_prefilter", "filtered_fields")
DIRECT = {
    "center": (), "transfer": ("clipped_line", "clipped_both"),
    "recheck": ("ruled_line", "ruled_both"), "grid": ("spanning_line", "spanning_fields"),
}


def longest(text):
    """Use the same, label-free longest-line control as the per-dataset comparisons."""
    parts = text.splitlines() or [text]
    return max(parts, key=lambda s: len(letters(s))) if len(parts) > 1 else text


def evaluate(args, inputs):
    for batch in args.batch:
        name, suites = BATCHES[batch]
        matrix = args.root / batch
        lock = ROOT / f"configs/datasets/{name}.lock.json"
        inputs[str(lock)] = digest(lock)
        spec = read(lock)["manifests"]
        for suite in suites:
            manifest = matrix / suite / "manifest.jsonl"
            if digest(manifest) != spec[suite]:
                raise ValueError("Inputs changed")
            pp6 = load_control(matrix / suite, inputs)
            if not pp6:
                raise ValueError("Missing CTC baseline")
            shared = None
            excluded = set()
            tables = {}
            methods = MAIN + DIRECT[batch] + (() if args.early else FILTERS)
            for model in DEFAULT_MODELS:
                records = matrix_data(matrix, model, [suite], args.bench, inputs)
                if records is None:
                    raise ValueError(f"Missing {suite} on {model}")
                rows, systems = records
                if shared is not None and rows != shared:
                    raise ValueError("Different inputs between readers")
                shared = rows
                excluded.update(k for k, r in systems["baseline"].items() if r["at_limit"])
                systems["ctc_only"] = pp6
                systems["longest_raw"] = {
                    k: dict(pred=longest(r["pred"])) for k, r in systems["baseline"].items()
                }
                keys = {row["sample_id"] for row in rows}
                if any(set(systems[method]) != keys for method in methods):
                    raise ValueError("Incomplete comparison")
                tables[model] = systems
            for subset, removed in (("all", set()), ("uncapped", excluded)):
                chosen = [r for r in shared if r["sample_id"] not in removed]
                for model, systems in tables.items():
                    for method in methods:
                        stats = best_substring.summarize(chosen, systems["baseline"], systems[method])
                        if method == "longest_raw" and stats["beyond"]:
                            raise ValueError("A literal substring cannot exceed the oracle")
                        yield dict(batch=batch, suite=suite, model=model, subset=subset,
                                   method=method, omitted=len(removed), **stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", choices=BATCHES, nargs="+", required=True)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--early", action="store_true", help="Do not require the two prefilter methods")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len(args.batch) != len(set(args.batch)):
        p.error("Repeated batch")
    inputs = {str(path): digest(path) for path in [__file__, best_substring.__file__]}
    print(write_table(evaluate(args, inputs), args.output), "comparisons against the best substring")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, output_sha256=digest(args.output), early=args.early,
    ))
