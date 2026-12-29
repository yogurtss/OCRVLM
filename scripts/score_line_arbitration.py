#!/usr/bin/env python3
"""Score matched single-line refusal tests with and without all budget failures."""

import argparse
import csv
from pathlib import Path

from score_dataset_metrics import matrix_data
from score_evidence import DEFAULT_MODELS, limit_union, load_lines
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import line_arbitration
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "center": ("evidence_lines", ("hwdb_followup", "vis_followup")),
    "transfer": ("line_transfer", ("hwdb_test8", "hwdb_passage", "vis_transfer")),
    "recheck": ("line_recheck", ("hwdb_recheck", "vis_recheck")),
}
CONTROLS = (
    "baseline",
    "ctc_only",
    "center_prompt",
    "cover_lines",
    "span_fusion",
    "evidence_lines",
    "checked_fields",
    "masked_always",
    "horizontal_always",
    "center_read",
    "isolated_line",
    "center_isolated",
    "center_both",
)


def comparisons(systems):
    if "filtered_fields" in systems:
        for parent in (
            "line_prefilter",
            "checked_fields",
            "clipped_both",
            "ruled_both",
            "ctc_only",
            "cover_lines",
        ):
            yield parent, "filtered_fields", True
    for name in systems:
        yield "baseline", name, True
    for name, prior in (
        (
            "ruled_line",
            ("clipped_line", "center_isolated", "center_prompt", "masked_always", "line_prefilter"),
        ),
        ("ruled_both", ("clipped_both", "center_both", "checked_fields", "ruled_line")),
        ("ruled_format", ("ruled_line",)),
        ("clipped_line", ("center_isolated", "masked_always", "center_prompt")),
        ("clipped_both", ("center_both", "checked_fields", "clipped_line")),
    ):
        for prev in prior + ("cover_lines", "ctc_only"):
            if prev in systems:
                yield prev, name, True


def score(matrix, bench, suite, manifest, inputs, direct, require_prompt):
    excluded = limit_union(matrix, DEFAULT_MODELS, [suite], inputs)
    for model in DEFAULT_MODELS:
        data = matrix_data(matrix, model, [suite], bench, inputs)
        if data is None:
            raise ValueError(f"No traces for {model}")
        rows, methods = data
        if inputs[str(matrix / suite / "manifest.jsonl")] != manifest:
            raise ValueError("Manifest mismatch")
        systems = load_lines(matrix, [suite], model, methods, inputs, require_ctc=True)
        if "checked_fields" not in systems:
            raise ValueError("Missing field checks")
        if require_prompt and "center_prompt" not in methods:
            raise ValueError("Missing center prompt")
        for method in direct:
            if method not in methods:
                raise ValueError(f"Missing direct verification for {method}")
        outputs = {k: systems[k] for k in CONTROLS if k in systems}
        outputs.update(line_arbitration.arbitrate(bench, rows, systems, methods))
        for variant in ("line_prefilter", "filtered_fields"):
            if variant in methods:
                outputs[variant] = methods[variant]
        for level, sample in [
            ("all", rows),
            ("uncapped", [r for r in rows if r["sample_id"] not in excluded]),
        ]:
            for result in measure(sample, outputs, matrix_pair, comparisons(outputs)):
                yield dict(
                    model=model,
                    suite=suite,
                    subset=level,
                    any_capped=len(excluded),
                    verified=int(result["method"] in methods),
                    **result,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--batch", choices=SOURCES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-direct", nargs="+", default=[])
    p.add_argument("--require-prompt", action="store_true")
    args = p.parse_args()
    source, suites = SOURCES[args.batch]
    lock = ROOT / "configs/datasets" / (source + ".lock.json")
    hashes = read(lock)["manifests"]
    inputs = {str(lock): digest(lock), "decisions": digest(line_arbitration.__file__)}
    rows = []
    for suite in suites:
        print(suite, flush=True)
        rows.extend(
            score(
                args.root / args.batch,
                args.bench,
                suite,
                hashes[suite],
                inputs,
                args.require_direct,
                args.require_prompt,
            )
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(rows), "paired scores")


if __name__ == "__main__":
    main()
