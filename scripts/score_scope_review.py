#!/usr/bin/env python3
"""Reproduce a fixed scope-dependent choice on existing full-miniset predictions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, SETS
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import document_guard, paragraph_edge, scope_review, table_reflow
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import write_table


COHORTS = (
    "mini", "archive", "public_dev", "public_test", "screen_check", "screen_repeat",
    "hme_dev", "hme_check", "hme_all", "natural_blocks", "paired_text", "natural_text",
    "small_text",
)


def scope(task, granularity):
    if task in ("table", "formula"):
        return task
    if task != "text" or granularity not in ("line", "block"):
        raise ValueError("Expected a known input extent")
    return "line" if granularity == "line" else "paragraph"


def line_data(args, model, suites, rows, baseline, inputs):
    """Rejoin repeated historical line images by ID, pixels and native decoder settings."""
    path = args.lines / "vis_check"
    original = read(args.matrix / suites[0] / model / "run.json")
    other = read(path / model / "run.json")
    if any(original[k] != other[k] for k in ("model", "local_weights", "seed", "runtime")):
        raise ValueError("Historical lines were read with different settings")
    data = matrix_data(args.lines, model, ["vis_check"], args.bench, inputs)
    if data is None:
        raise ValueError("No direct line results")
    line_rows, responses = data
    by_key = {r["sample_id"]: r for r in line_rows}
    for row in rows:
        key = row["sample_id"]
        if any(row[f] != by_key[key][f] for f in ("image", "gt", "group_id", "task")):
            raise ValueError(f"Mismatched line identity at {key}")
        file = args.bench / row["image"]
        inputs[str(file)] = digest(file)
        for field in ("pred", "n_tokens", "at_limit", "token_ids"):
            if baseline[key][field] != responses["baseline"][key][field]:
                raise ValueError(f"Line baseline changed at {key}")
    return responses


def previous(kind, model, methods, lines):
    """Use the previous single-line method on every model and the Paddle-only region policy."""
    refs = {}
    if kind == "line":
        refs["cover_lines"] = lines["cover_lines"]
    if model in ("paddle18", "paddle16"):
        refs["document_fusion"] = methods["document_fusion"]
        if kind == "table":
            refs["document_fusion_frame"] = methods["document_fusion_frame"]
    return refs


def evaluate(args, cohort, model, inputs, upstream):
    suites = SETS[cohort]
    data = matrix_data(args.matrix, model, suites, args.bench, inputs)
    if data is None:
        raise ValueError(f"No matrix for {cohort} on {model}")
    rows, methods = data
    if cohort == "archive":
        rows = archive_groups(rows)
    groups = defaultdict(list)
    for row in rows:
        kind = scope(row["task"], row.get("granularity"))
        dataset = (DATASETS | LOCAL)[row["source"]]
        groups[dataset, kind].append(row)
    for (dataset, kind), cases in groups.items():
        refs = ["baseline", "document_evidence"]
        if kind == "paragraph":
            refs.extend(["printed_agreement", "paragraph_coverage"])
        pool = {key: methods[key] for key in refs}
        counts = Counter()
        selected = {}
        lines = None
        if kind == "line":
            if args.lines is None:
                raise ValueError("Supply the matrix containing vis_check via --lines")
            lines = line_data(args, model, suites, cases, pool["baseline"], inputs)
            selected = lines[scope_review.METHODS["line"]]
        else:
            for row in cases:
                key = row["sample_id"]
                base, alternate = (pool[ref][key] for ref in refs[:2])
                if kind == "formula":
                    pred = scope_review.formula(base, alternate)
                elif kind == "table":
                    pred, _ = scope_review.preserve_table(base, alternate)
                else:
                    path = args.bench / row["image"]
                    inputs[str(path)] = digest(path)
                    with Image.open(path) as f:
                        if row.get("pixel_sha256") and pixel_hash(f) != row["pixel_sha256"]:
                            raise ValueError("Changed paragraph image")
                        pred, accepted = scope_review.paragraph(
                            f.convert("RGB"), base, alternate, pool["paragraph_coverage"][key],
                            pool["printed_agreement"][key],
                        )
                    counts[accepted] += 1
                selected[key] = dict(pred=pred)
        if args.compare_previous:
            extra = previous(kind, model, methods, lines)
            refs.extend(extra)
            pool.update(extra)
        pool["review"] = selected
        pairs = [(ref, "review", True) for ref in refs]
        if not args.appendix:
            pairs += [("baseline", ref, True) for ref in refs]
        protocol = {OMNI: "v16", REAL: "v15"}.get(
            dataset, "local_crop" if dataset in LOCAL.values() else "dataset"
        )
        scorer = upstream if dataset in (OMNI, REAL) else matrix_pair
        for result in measure(cases, pool, scorer, pairs):
            yield dict(
                cohort=cohort, protocol=protocol, model=model, scope=kind,
                policy=scope_review.METHODS[kind],
                review_added=counts["coverage"], review_edge=counts["drop_top"] + counts["drop_bottom"],
                review_spelling=counts["spelling"], **result,
            )
        print(cohort, model, dataset, kind, len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--lines", type=Path)
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--appendix", action="store_true")
    p.add_argument(
        "--compare-previous", action="store_true",
        help="Require direct document_fusion on Paddle and cover_lines on legacy single lines",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {
        val: digest(val) for val in (
            __file__, scope_review.__file__, paragraph_edge.__file__, document_guard.__file__,
            table_reflow.__file__,
        )
    }
    upstream = upstream_pairs(args.upstream_root)
    results = (
        row for cohort in args.cohorts for m in args.models
        for row in evaluate(args, cohort, m, inputs, upstream)
    )
    print(write_table(results, args.output), "comparisons")
    save(
        args.output.with_suffix(".inputs.json"),
        dict(inputs=inputs, revisions=REVISIONS, output_sha256=digest(args.output)),
    )
