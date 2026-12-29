#!/usr/bin/env python3
"""Evaluate conservative edge-line removal on the complete typed text regions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from score_evidence import SETS, DEFAULT_MODELS
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import paragraph_edge
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.omni_upstream import upstream_pairs
from ocr_mech.metrics.region_extent import coverage_counts
from ocr_mech.report.evidence_tables import write_table


def report(args, cohort, model, inputs, upstream):
    rows, systems = matrix_data(args.matrix, model, SETS[cohort], args.bench, inputs)
    if cohort == "archive":
        rows = archive_groups(rows)
    refs = ["baseline", "document_evidence", "document_extent"]
    if "paragraph_coverage" in systems:
        refs.append("paragraph_coverage")
    elif args.require_paragraph:
        raise ValueError("Missing paragraph traces")
    for dataset in (OMNI, REAL):
        cases = [r for r in rows if r["task"] == "text" and DATASETS.get(r["source"]) == dataset]
        if not cases:
            continue
        counts = Counter()
        results = defaultdict(dict)
        for row in cases:
            key = row["sample_id"]
            p = args.bench / row["image"]
            inputs[str(p)] = digest(p)
            with Image.open(p) as image:
                if row.get("pixel_sha256") and pixel_hash(image) != row["pixel_sha256"]:
                    raise ValueError("Unexpected paragraph input")
                readings, state = paragraph_edge.choices(image, *(systems[m][key] for m in refs))
            counts[state] += 1
            for name, pred in readings.items():
                results[name][key] = dict(pred=pred)
        compared = [(ref, name, True) for ref in refs for name in results]
        if not args.appendix:
            compared.extend(("baseline", name, True) for name in refs)
        pool = {**{ref: systems[ref] for ref in refs}, **results}
        for item in measure(cases, pool, upstream, compared):
            yield dict(
                cohort=cohort,
                model=model,
                protocol="v16" if dataset == OMNI else "v15",
                **item,
                **coverage_counts(cases, pool[item["method"]]),
                removed_top=counts["drop_top"],
                removed_bottom=counts["drop_bottom"],
                rejected_additions=counts["keep_top"] + counts["keep_bottom"],
                unsupported=counts["unsupported"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument(
        "--cohorts",
        nargs="+",
        choices=[
            "mini",
            "archive",
            "public_dev",
            "public_test",
            "screen_check",
            "screen_repeat",
            "paired_text",
            "natural_text",
            "small_text",
            "natural_blocks",
        ],
        required=True,
    )
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--require-paragraph", action="store_true")
    p.add_argument(
        "--appendix", action="store_true", help="Omit already exported reference methods"
    )
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {"driver": digest(__file__), "policy": digest(paragraph_edge.__file__)}
    upstream = upstream_pairs(args.upstream_root)
    print(
        write_table(
            (
                r
                for cohort in args.cohorts
                for m in args.models
                for r in report(args, cohort, m, inputs, upstream)
            ),
            args.output,
        ),
        "comparisons",
    )
    save(args.output.with_suffix(".inputs.json"), inputs)
