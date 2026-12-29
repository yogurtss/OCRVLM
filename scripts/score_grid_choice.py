#!/usr/bin/env python3
"""Compare real grid selectors to annotation-only ceilings on the same logged candidates."""

import argparse
from collections import defaultdict
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import SETS
from ocr_mech.config import digest, save
from ocr_mech.interventions import document_guard, grid_choice, table_reflow
from ocr_mech.metrics import grid_choice as metrics
from ocr_mech.metrics.dataset_scores import DATASETS, HME, OMNI, REAL
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table

GROUPS = (
    "mini",
    "archive",
    "public_dev",
    "public_test",
    "screen_check",
    "screen_repeat",
    "hme_dev",
    "hme_check",
    "natural_blocks",
    "paired_text",
    "natural_text",
    "small_text",
)


def compute(args, inputs):
    pair = upstream_pairs(args.upstream_root)
    for cohort in args.cohorts:
        common = None
        for model in args.models:
            data = matrix_data(args.matrix, model, SETS[cohort], args.bench, inputs)
            if data is None:
                raise ValueError("Missing document matrix")
            rows, systems = data
            if common is not None and common != rows:
                raise ValueError("Different input regions")
            common = rows
            by_source = defaultdict(list)
            for r in archive_groups(rows) if cohort == "archive" else rows:
                dataset = DATASETS.get(r["source"])
                if dataset in {OMNI, REAL, HME}:
                    by_source[dataset, r["task"]].append(r)
            if not by_source:
                raise ValueError("No eligible document regions")
            for (dataset, task), subset in by_source.items():
                print(model, cohort, dataset, task, len(subset), flush=True)
                for record in metrics.scores(subset, systems, pair):
                    yield dict(cohort=cohort, model=model, **record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--cohorts", choices=GROUPS, nargs="+", required=True)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {
        path: digest(path)
        for path in (
            __file__,
            document_guard.__file__,
            table_reflow.__file__,
            grid_choice.__file__,
            metrics.__file__,
        )
    }
    print(write_table(compute(args, inputs), args.output), "selection comparisons")
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            revisions=REVISIONS,
            output_sha256=digest(args.output),
        ),
    )
