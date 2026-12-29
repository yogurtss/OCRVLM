#!/usr/bin/env python3
"""Break down non-trimmable gains by registered source and unique surrounding characters."""

import argparse
from pathlib import Path

from score_best_substring import DIRECT, FILTERS
from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS
from score_line_overlap import SUITES, load_ink
from ocr_mech.config import digest, save
from ocr_mech.metrics import best_substring, line_anchors
from ocr_mech.report.evidence_tables import write_table

BATCH = {"validation": "center", "test": "transfer", "recheck": "recheck", "grid": "grid"}


def compute(args, inputs):
    links, labels = load_ink(args.alignment, args.split, args.source, inputs)
    inputs[str(args.source)] = digest(args.source)
    batch = BATCH[args.split]
    methods = ("cover_lines", *DIRECT[batch]) + (() if args.early else FILTERS)
    covered = set()
    for suite in SUITES[args.split]:
        common = None
        for model in DEFAULT_MODELS:
            data = matrix_data(args.root / batch, model, [suite], args.bench, inputs)
            if data is None:
                raise ValueError("No paired predictions")
            rows, systems = data
            if common is not None and common != rows:
                raise ValueError("Different samples across readers")
            common = rows
            for method in methods:
                for context in (4, 2):
                    entries = []
                    for row in rows:
                        i, key = row["meta"]["row_index"], row["sample_id"]
                        if i not in links or labels[i] != row["gt"] or i in covered:
                            raise ValueError("Different source labels or repeated row")
                        donors = [labels[v["donor"]] for v in links[i].values()]
                        old, new = (systems[k][key]["pred"] for k in ("baseline", method))
                        entries.append(line_anchors.descriptions(labels[i], donors, old, new, context))
                    for summary in line_anchors.aggregate(entries):
                        yield dict(suite=suite, model=model, method=method, context=context, **summary)
        unique = {r["meta"]["row_index"] for r in common}
        if len(unique) != len(common):
            raise ValueError("Repeated row index")
        covered.update(unique)
    if covered != set(links):
        raise ValueError("Registration coverage differs from requested rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=BATCH)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--early", action="store_true", help="Skip the two prefilter methods")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {str(p): digest(p) for p in [__file__, best_substring.__file__, line_anchors.__file__]}
    print(write_table(compute(args, inputs), args.output), "source summaries")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, output_sha256=digest(args.output), early=args.early,
    ))
