#!/usr/bin/env python3
"""Check the two endpoints of a boundary experiment against independent single-image reads."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from pathlib import Path

from score_public_mini import paired
from ocr_mech.config import digest, read, save
from ocr_mech.data import natural_edges
from ocr_mech.data.server import read_rows
from ocr_mech.metrics import boundary_content
from ocr_mech.metrics.dataset_scores import compare, evaluate
from ocr_mech.report.evidence_tables import MODELS, write_table


MATRICES = dict(hwdb_followup="center", hwdb_test8="transfer", hwdb_passage="transfer")
METHODS = (
    "original", "isolated", "first", "stop", "first_stop", "three_stop",
    "hide_top", "hide_bottom", "top_bottom", "bottom_top",
)


def flags(a, b, single, center):
    matches_a = a["pred"] == single["pred"]
    matches_b = b["pred"] == center["masked"]
    limit = a["truncated"] or b["truncated"]
    return dict(
        same_original=matches_a, same_tokens=a["ids"] == single["token_ids"],
        same_masked=matches_b, both=matches_a and matches_b,
        endpoint_capped=limit, original_uncapped=not a["truncated"],
        stable=matches_a and matches_b and not limit,
    )


def summarize(cases):
    rows, systems, counts = {k: [] for k in ("all", "original_uncapped", "stable")}, {}, Counter()
    for row, batch, single, center in cases:
        key = row["sample_id"]
        results = flags(batch["original"], batch["isolated"], single, center)
        counts.update({k: int(v) for k, v in results.items()})
        for label, subset in rows.items():
            if label == "all" or results[label]:
                subset.append(row)
        for name in METHODS:
            systems.setdefault(name, {})[key] = batch[name]
        systems.setdefault("native", {})[key] = single
        systems.setdefault("native_center", {})[key] = dict(pred=center["masked"])
    for label, subset in rows.items():
        if not subset:
            continue
        scored = {k: evaluate(subset, v) for k, v in systems.items()}
        for name, score in scored.items():
            ref = "native" if name.startswith("native") else "original"
            yield dict(
                sample=label, all_rows=len(cases), **counts, method=name, reference=ref,
                **compare(scored[ref], score, interval=True),
            )


def collect(args, model, suite, selected, known, inputs):
    folder = args.root / MATRICES[suite] / suite / model
    manifest = folder.parent / "manifest.jsonl"
    files = [folder / name for name in ("run.json", "baseline.jsonl", "center_audit.jsonl")]
    inputs.update({str(p): digest(p) for p in [manifest, *files]})
    run = read(files[0])
    if run["manifest_sha256"] != inputs[str(manifest)]:
        raise ValueError("Stale manifest")
    rows = read_rows(manifest)
    original, masked = [paired(path, rows) for path in files[1:]]
    lookup = {r["sample_id"]: r for r in rows}
    for row, band, reg in selected:
        key = row["sample_id"]
        path = args.decisions / suite / model / (key + ".json")
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != known[str(path)] or lookup[key] != row:
            raise ValueError("Unmatched input or trace")
        data = read(path)
        spec = data["protocol"]
        if (spec["sample"], spec["pixels"], spec["registration"], spec["suite"]) != (
            key, row["pixel_sha256"], reg, suite
        ) or any(spec[k] != run[k] for k in ("model", "runtime", "seed")):
            raise ValueError("Different generation configuration")
        if spec["mask"] != asdict(band) or masked[key]["band"] != spec["mask"]:
            raise ValueError("Different central mask")
        yield row, data["item"]["readings"], original[key], masked[key]


def run(args, inputs):
    effects = args.decisions / "effects.csv"
    provenance = effects.with_suffix(".inputs.json")
    inputs.update({str(p): digest(p) for p in (effects, provenance)})
    record = read(provenance)
    if record["output_sha256"] != inputs[str(effects)]:
        raise ValueError("Changed reference table")
    with effects.open(encoding="utf8") as handle:
        expected = {
            (r["suite"], r["model"], r["method"]): (int(r["n"]), int(r["edits"]))
            for r in csv.DictReader(handle) if r["reference"] == "original"
        }
    for suite in MATRICES:
        _, selected = natural_edges.eligible(suite, args.bench, args.root / "alignment", args.locks)
        for model in MODELS:
            cases = list(collect(args, model, suite, selected, record["inputs"], inputs))
            records = boundary_content.content_report(cases, flags) if args.content else summarize(cases)
            for row in records:
                method = row["method"]
                if row["sample"] == "all" and row.get("normalization", "raw") == "raw" and (
                    method in METHODS and expected[suite, model, method] != (row["n"], row["edits"])
                ):
                    raise ValueError("Inconsistent reference score")
                yield dict(suite=suite, model=model, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--locks", type=Path, default=Path("configs/datasets"))
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {p: digest(p) for p in (__file__, boundary_content.__file__)}
    print(write_table(run(args, inputs), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
