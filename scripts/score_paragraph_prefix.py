#!/usr/bin/env python3
"""Measure stopping after a readable prefix on paired paragraph transcriptions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import SETS
from ocr_mech.config import digest, save
from ocr_mech.interventions import paragraph_coverage, paragraph_prefix
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.region_extent import coverage_counts
from ocr_mech.report.evidence_tables import MODELS, write_table


COHORTS = (
    "mini", "archive", "public_dev", "public_test", "screen_check", "screen_repeat",
    "paired_text", "natural_text", "small_text",
)


def results(rows, systems, pair):
    """Score the full denominator, including unchanged short, invalid and single-row reads."""
    counts = Counter()
    pool = defaultdict(dict)
    main = paragraph_prefix.SINGLE
    for r in rows:
        key = r["sample_id"]
        if key in pool["baseline"]:
            raise ValueError("Repeated paragraph")
        base, cropped, logs = [
            systems[name][key] for name in ("baseline", "paragraph_coverage", "document_evidence")
        ]
        if paragraph_coverage.controls(base, cropped)[0]["paragraph_coverage"] != cropped["pred"]:
            raise ValueError(f"Cannot reproduce prior coverage choice on {key}")
        methods, stats = paragraph_prefix.choose(base, cropped, logs)
        counts.update(stats)
        counts["extra_full"] += base["pred"] == cropped["pred"] != methods[main]
        counts["extra_any"] += base["pred"] == cropped["pred"] != methods["prefix_recovery"]
        pool["baseline"][key] = base
        pool["paragraph_coverage"][key] = cropped
        for name, text in methods.items():
            pool[name][key] = dict(pred=text)
    contrasts = [("baseline", m, True) for m in pool]
    contrasts += [("paragraph_coverage", m, True) for m in (main, *paragraph_prefix.HYBRID)]
    contrasts += [(name, main, True) for name in ("d_zoom", "d_long", "d_prefix", "d_capacity")]
    contrasts += [("longest_grid", "prefix_recovery", True)]
    for item in measure(rows, pool, pair, contrasts):
        method = item["method"]
        yield dict(
            **item, **counts, **coverage_counts(rows, pool[method]),
            uses_grid_log=int(method in (*paragraph_prefix.HYBRID, "longest_grid")),
        )


def evaluate(args, inputs):
    pair = upstream_pairs(args.upstream_root)
    for cohort in args.cohorts:
        first = None
        for model in args.models:
            data = matrix_data(args.matrix, model, SETS[cohort], args.bench, inputs)
            if data is None:
                raise ValueError("Missing matrix")
            rows, outputs = data
            if first is not None and rows != first:
                raise ValueError("Changed input order")
            first = rows
            groups = defaultdict(list)
            for row in archive_groups(rows) if cohort == "archive" else rows:
                dataset = DATASETS.get(row["source"])
                if row["task"] == "text" and dataset in (OMNI, REAL):
                    groups[dataset].append(row)
            if not groups:
                raise ValueError("No paragraphs")
            for dataset, group in groups.items():
                print(cohort, model, dataset, len(group), flush=True)
                for r in results(group, outputs, pair):
                    yield dict(cohort=cohort, model=model, **r)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--cohorts", choices=COHORTS, nargs="+", required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logs = {f: digest(f) for f in (
        __file__, paragraph_coverage.__file__, paragraph_prefix.__file__
    )}
    print(write_table(evaluate(args, logs), args.output), "comparisons")
    save(
        args.output.with_suffix(".inputs.json"),
        dict(inputs=logs, revisions=REVISIONS, output_sha256=digest(args.output)),
    )
