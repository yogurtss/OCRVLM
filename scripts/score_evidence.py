#!/usr/bin/env python3
"""Recompute grouped OCR metrics and paired controls on complete, fixed prediction sets."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from evidence_ctc import load_control
from review_line_fields import load_reviews
from score_dataset_metrics import COHORTS, matrix_data

from ocr_mech.config import digest, read, save
from ocr_mech.metrics.dataset_scores import CASIA, DATASETS, OMNI, REAL, VIS, matrix_pair
from ocr_mech.data.server import read_rows
from ocr_mech.metrics.evidence import (
    ablate,
    center_controls,
    grid_controls,
    isolation_controls,
    measure,
)
from ocr_mech.metrics.mini_cases import ARCHIVE, LOCAL, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs

SETS = dict(
    COHORTS,
    followup=["vis_followup", "hwdb_followup"],
    mini=["mini"],
    archive=list(ARCHIVE),
    natural_dev=["natural_dev"],
    natural_blocks=["natural_blocks"],
    natural_text=["natural_text"],
    paired_text=["paired_text"],
    small_text=["small_text"],
    natural_reduced=["natural_text"],
    small_reduced=["small_text"],
    funsd_pairs=["funsd_pairs"],
    transfer=["vis_transfer", "hwdb_test8"],
    recheck=["vis_recheck", "hwdb_recheck"],
    grid_check=["vis_grid", "hwdb_grid"],
    hwdb_passage=["hwdb_passage"],
    hwdb_test8=["hwdb_test8"],
    vis_transfer=["vis_transfer"],
    hwdb_followup=["hwdb_followup"],
)
REFERENCE = (
    "baseline", "cover_lines", "span_fusion", "span_whole", "cover_native", "span_first",
    "center_prompt",
)
DEFAULT_MODELS = ["paddle18", "paddle16", "ovis"]


def load_lines(root, suites, model, methods, inputs, *, require_ctc=False):
    """Use the previous and new traces for the exact same rows, including refusals."""
    params = read(root / suites[0] / model / "run.json")["methods"]
    result = {name: methods[name] for name in REFERENCE if name in methods}
    control = {}
    for s in suites:
        block = load_control(root / s, inputs)
        if block is None:
            if require_ctc:
                raise FileNotFoundError(f"Missing CTC control for {s}")
            control = {}
            break
        if control.keys() & block.keys():
            raise ValueError("Overlapping CTC predictions")
        control.update(block)
    if control:
        if control.keys() != result["baseline"].keys():
            raise ValueError("Unpaired CTC control")
        result["ctc_only"] = control
    name = next((k for k in ("evidence_lines", "scope_lines") if k in methods), None)
    if name:
        result[name] = methods[name]
        if name == "evidence_lines":
            result["scope_lines"] = {
                k: {"pred": r.get("unchecked", r["pred"])} for k, r in methods[name].items()
            }
        if "cover_lines" in methods:
            result.update(
                ablate(
                    methods["baseline"],
                    methods["cover_lines"],
                    methods[name],
                    params[name]["spans"]["margin"],
                )
            )
        reviews = load_reviews([root / suite / model for suite in suites], name, inputs)
        if all(r is not None for r in reviews):
            fields = {k: r for series in reviews for k, r in series.items()}
            if fields.keys() != result["baseline"].keys():
                raise ValueError("Incomplete fields")
            result["checked_fields"] = fields
            result["number_guard"] = {
                k: dict(pred=r.get("numeric", methods[name][k]["pred"])) for k, r in fields.items()
            }
            result["inline_guard"] = {
                k: dict(pred=r.get("repaired", result["number_guard"][k]["pred"]))
                for k, r in fields.items()
            }
    for name in ("edge_audit", "window_audit", "edge_window", "edge_replay"):
        if name not in methods:
            continue
        edge = methods[name]
        if name in {"edge_audit", "window_audit"}:
            for key in ("direct_mask", "aligned_mask"):
                result[key] = {
                    k: {"pred": r.get(key, result["baseline"][k]["pred"])} for k, r in edge.items()
                }
        if name == "window_audit":
            result["edge_replay"] = {
                k: {"pred": r.get("stop_only", result["baseline"][k]["pred"])}
                for k, r in edge.items()
            }
        key = {"edge_audit": "edge_replay", "window_audit": "edge_window"}.get(name, name)
        for k, r in result.get(key, {}).items():
            if r["pred"] != edge[k]["pred"]:
                raise ValueError(f"Audit and primary method differ on {k}")
        result[key] = edge
    result.update(isolation_controls(result))
    result.update(center_controls(result, methods.get("center_audit")))
    for name in (
        "isolated_line", "isolated_checked", "center_read",
        "isolated_retry", "center_isolated", "center_both",
    ):
        if name in methods:
            if name in result:
                for key, record in result[name].items():
                    if record["pred"] != methods[name][key]["pred"]:
                        raise ValueError(f"Offline and online {name} differ at {key}")
            result[name] = methods[name]
    return result


def limit_union(root, models, suites, inputs):
    """Exclude a failure on any model from all models, for sensitivity analysis only."""
    exclusions = set()
    for suite in suites:
        for model in models:
            path = root / suite / model / "baseline.jsonl"
            inputs[str(path)] = digest(path)
            exclusions.update(r["sample_id"] for r in read_rows(path) if r["at_limit"])
    return exclusions


def score(args, model, cohort, upstream, inputs):
    suites = SETS[cohort]
    data = matrix_data(args.matrix, model, suites, args.bench, inputs)
    if data is None:
        raise FileNotFoundError(f"{model} has no run for {suites} in {args.matrix}")
    rows, methods = data
    if cohort == "archive":
        rows = archive_groups(rows)
    if cohort in {"natural_reduced", "small_reduced"}:
        from ocr_mech.metrics.region_extent import resized_pairs

        records = []
        for name in ("natural_text", "small_text"):
            path = args.matrix / name / "manifest.jsonl"
            inputs[str(path)] = digest(path)
            records.append(read_rows(path))
        keep = resized_pairs(*records)
        rows = [r for r in rows if r["sample_id"] in keep]
    exclusions = (
        limit_union(args.matrix, args.models, suites, inputs) if args.omit_at_limit else set()
    )
    parts = defaultdict(list)
    for r in rows:
        parts[(DATASETS | LOCAL)[r["source"]], r["task"]].append(r)
    for (dataset, _), batch in parts.items():
        dropped = sum(r["sample_id"] in exclusions for r in batch)
        batch = [r for r in batch if r["sample_id"] not in exclusions]
        if not batch:
            raise ValueError("No samples left after removing truncated reads")
        grid_notes = {}
        if dataset in {VIS, CASIA}:
            selected = load_lines(
                args.matrix, suites, model, methods, inputs, require_ctc=args.require_ctc
            )
            if args.arbitrate:
                from PIL import Image

                from ocr_mech.data.single_reader import pixel_hash
                from ocr_mech.metrics.line_arbitration import arbitrate

                # Older VisCGEC manifests did not record pixel hashes. Bind these
                # to the actual input files and include their digests for review.
                for row in rows:
                    if not row.get("pixel_sha256"):
                        image = args.bench / row["image"]
                        inputs[str(image)] = digest(image)
                        with Image.open(image) as im:
                            row["pixel_sha256"] = pixel_hash(im)
                selected.update(arbitrate(args.bench, rows, selected, methods))
                for name in (
                    "line_prefilter", "filtered_fields", "grid_line", "grid_fields",
                    "spanning_line", "spanning_fields",
                ):
                    if name in methods:
                        selected[name] = methods[name]
                if args.grid:
                    from ocr_mech.metrics import grid_lines

                    inputs[grid_lines.__file__] = digest(grid_lines.__file__)
                    grid_outputs, grid_notes = grid_lines.replay(args.bench, batch, selected)
                    selected.update(grid_outputs)
        else:
            selected = {
                k: methods[k]
                for k in (
                    "baseline",
                    "cover_lines",
                    "view_fusion",
                    "document_fusion",
                    "document_fusion_frame",
                )
                if k in methods
            }
        if (
            "paragraph_coverage" in methods and dataset in {OMNI, REAL}
            and batch[0]["task"] == "text"
        ):
            from ocr_mech.interventions.paragraph_coverage import controls as paragraph_options

            paragraphs = defaultdict(dict)
            for k, entry in methods["paragraph_coverage"].items():
                if entry["task"] != "text":
                    continue
                options, reason = paragraph_options(methods["baseline"][k], entry)
                if options["paragraph_coverage"] != entry["pred"]:
                    raise ValueError(f"Paragraph replay failed at {k}")
                if entry.get("views") and entry["reason"] != reason:
                    raise ValueError(f"Paragraph decision mismatch at {k}")
                for option, text in options.items():
                    paragraphs[option][k] = (
                        entry if option == "paragraph_coverage" else dict(pred=text)
                    )
            selected.update(paragraphs)
        if "formula_phase" in methods:
            from ocr_mech.metrics.formula_phase import controls

            selected["formula_phase"] = methods["formula_phase"]
            selected.update(controls(methods["baseline"], methods["formula_phase"]))
        if "document_extent" in methods and "document_evidence" not in methods:
            raise ValueError("Missing primary predictions for document extent")
        if "document_evidence" in methods:
            params = read(args.matrix / suites[0] / model / "run.json")["methods"]
            margin = params["document_evidence"]["grid"]["margin"]
            selected["document_evidence"] = methods["document_evidence"]
            selected.update(
                grid_controls(methods["baseline"], methods["document_evidence"], margin)
            )
        if "document_extent" in methods:
            from ocr_mech.interventions.document_extent import select

            replay = defaultdict(dict)
            for k, v in methods["document_extent"].items():
                chosen, reason = select(
                    methods["baseline"][k]["task"], methods["baseline"][k],
                    methods["document_evidence"][k], v["observation"], margin,
                )
                if v["pred"] != chosen["document_extent"] or reason != v["reason"]:
                    raise ValueError(f"Document extent replay failed at {k}")
                for method, text in chosen.items():
                    # Keep the original termination records for coverage diagnostics.
                    replay[method][k] = v if method == "document_extent" else dict(pred=text)
            selected.update(replay)
        if "document_guard" in methods:
            online = methods["document_guard"]
            for k, record in selected.get("document_guard", {}).items():
                if record["pred"] != online[k]["pred"]:
                    raise ValueError(f"Grid guard changed at {k}")
            selected["document_guard"] = online
        if args.require_fields and "checked_fields" not in selected:
            raise ValueError("Run review_line_fields.py on the complete cohort first")
        for name in args.methods:
            if name not in selected:
                selected[name] = methods[name]
        comparisons = [("baseline", n, n != "baseline") for n in selected]
        main = "evidence_lines" if "evidence_lines" in selected else "scope_lines"
        for name in dict.fromkeys(
            [main, "document_evidence", "document_guard", "document_extent",
             "paragraph_coverage", *args.methods]
        ):
            if name in selected:
                comparisons.extend(
                    (ref, name, True) for ref in selected if ref not in {name, "baseline"}
                )
        if "checked_fields" in selected and "checked_fields" not in args.methods:
            comparisons.extend(
                (ref, "checked_fields", True)
                for ref in (
                    main,
                    "cover_lines",
                    "span_whole",
                    "ctc_only",
                    "number_guard",
                    "inline_guard",
                )
                if ref in selected
            )
        if "edge_window" in selected and "edge_window" not in args.methods:
            comparisons.extend(
                (r, "edge_window", True)
                for r in ("direct_mask", "aligned_mask", "edge_replay", "longest_raw")
                if r in selected
            )
        for method, refs in {
            "center_read": (
                "horizontal_length",
                "masked_always",
                "center_limit",
                "limit_ctc",
                "longest_raw",
                "edge_window",
                "direct_mask",
                "isolated_line",
            ),
            "center_isolated": (
                "center_read",
                "isolated_line",
                "isolated_retry",
                "center_prompt",
                "horizontal_length",
                "limit_ctc",
                "direct_mask",
                "longest_raw",
                "cover_lines",
                "ctc_only",
            ),
            "isolated_retry": ("isolated_line", "center_read"),
            "ends_only": ("center_isolated",),
            "ends_checked": ("center_both",),
            "center_both": (
                "isolated_checked",
                "center_read",
                "cover_lines",
                "span_whole",
                "ctc_only",
                "checked_fields",
                "center_isolated",
                "center_cover",
                "center_checked",
                "center_prompt",
            ),
            "isolated_line": ("edge_window", "direct_mask", "longest_raw"),
            "isolated_checked": (
                main,
                "cover_lines",
                "checked_fields",
                "isolated_line",
                "isolated_cover",
                "direct_mask_checked",
                "edge_window_checked",
                "ctc_only",
            ),
        }.items():
            if method in selected and method not in args.methods:
                comparisons.extend((r, method, True) for r in refs if r in selected)
        protocol, pair = "dataset", matrix_pair
        if dataset in LOCAL.values():
            protocol = "local_crop"
        if dataset in {OMNI, REAL}:
            if upstream is None:
                raise ValueError("Supply --upstream-root for official block preprocessing")
            protocol, pair = ("v16" if dataset == OMNI else "v15"), upstream
        diagnostics = {}
        if dataset in {OMNI, REAL} and batch[0]["task"] == "text":
            from ocr_mech.metrics.region_extent import coverage_counts

            diagnostics = {k: coverage_counts(batch, method) for k, method in selected.items()}
        if "formula_phase" in selected:
            from ocr_mech.metrics.formula_phase import matches, stability

            invariance = stability(batch, selected["formula_phase"])
            diagnostics = {
                k: {**invariance, **matches(batch, system)} for k, system in selected.items()
            }
        for record in measure(batch, selected, pair, comparisons):
            if diagnostics:
                record.update(diagnostics[record["method"]])
            record.update(grid_notes.get(record["method"], {}))
            yield dict(cohort=cohort, model=model, protocol=protocol, dropped=dropped, **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", choices=list(SETS), required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--methods", nargs="*", default=[])
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--omit-at-limit", action="store_true")
    parser.add_argument("--require-ctc", action="store_true")
    parser.add_argument("--require-fields", action="store_true")
    parser.add_argument("--arbitrate", action="store_true", help="Replay single-line vetoes")
    parser.add_argument("--grid", action="store_true", help="Check the single-read grid veto")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.grid and not (args.arbitrate and args.require_fields):
        parser.error("--grid needs --arbitrate and --require-fields")
    upstream = upstream_pairs(args.upstream_root) if args.upstream_root else None
    inputs = {}
    records = []
    for cohort in args.cohorts:
        for model in args.models:
            records.extend(score(args, model, cohort, upstream, inputs))
            print(model, cohort, len(records), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf8") as f:
        keys = dict.fromkeys(k for record in records for k in record)
        writer = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            revisions=REVISIONS if upstream else {},
            omit_at_limit=args.omit_at_limit,
            models=args.models,
            cohorts=args.cohorts,
            bootstrap=dict(seed=20261226, draws=10000, unit="group_id"),
            output_sha256=digest(args.output),
        ),
    )


if __name__ == "__main__":
    main()
