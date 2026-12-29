#!/usr/bin/env python3
"""Score the shared FUNSD fields under their strict, whitespace-sensitive task."""

import argparse
from collections import defaultdict
from pathlib import Path

import probe_word_controls as words
import score_word_support as support
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import scope_review, word_literal
from ocr_mech.metrics.evidence import measure
from ocr_mech.report.evidence_tables import MODELS, write_table


def align(fields, controls):
    mapping = {r["sample_id"]: r for r in controls}
    if len(mapping) != len(controls) or len(fields) != len(mapping) or (
        {r["sample_id"] for r in fields} != mapping.keys()
    ):
        raise ValueError("Inconsistent FUNSD selection")
    for row in fields:
        other = mapping[row["sample_id"]]
        if row["source"] != "funsd_word" or any(
            row[f] != other[f] for f in ("group_id", "gt", "pixel_sha256")
        ):
            raise ValueError("Changed FUNSD box or exact transcription")
    return [mapping[r["sample_id"]] for r in fields]


def compare_fields(args, cfg, model, inputs):
    bench = Path(cfg["bench_root"])
    rows, matrix = matrix_data(args.matrix, model, ["funsd_pairs"], bench, inputs)
    control = align(rows, words.manifest(bench, "ordinary"))
    systems = defaultdict(dict)
    short = support.systems(cfg, args.words, model, "ordinary", control, inputs)
    for r, local, (results, _) in zip(rows, control, short, strict=True):
        key = r["sample_id"]
        # Different paths, same RGB content. The long and short reads have different token limits.
        if words.load_image(bench, r).size != words.load_image(bench, local).size:
            raise ValueError("Image shape changed")
        base = matrix["baseline"][key]
        obs = read(args.words / "ordinary" / model / (key + ".json"))["item"]["raw"]
        if obs["truncated"] or base["at_limit"] or (
            obs["ids"] != base["token_ids"] or obs["pred"] != base["pred"]
        ):
            raise ValueError(f"Word and full baseline disagree on {key}")
        for name in ("baseline", "document_evidence", "document_extent"):
            systems[name][key] = matrix[name][key]
        for name in ("pp6", "confirmed", "support_ctc", "support_four", "separated"):
            systems[name][key] = dict(pred=results[name])
        systems["compact"][key] = dict(pred=results["raw"])
        systems["literal"][key] = dict(pred=word_literal.literal(results["raw"]))
        systems["review"][key] = dict(pred=results[scope_review.METHODS["word"]])
    for kind in ("all", "letters", "numbers"):
        subset = [
            row for row in rows
            if kind == "all" or (row["stratum"] == "numbers") == (kind == "numbers")
        ]
        if len(subset) != (100 if kind == "all" else 50):
            raise ValueError("Mismatched original word strata")
        pairs = [("baseline", m, True) for m in systems]
        pairs += [("compact", k, True) for k in ("literal", "review", "support_ctc", "support_four")]
        for score in measure(subset, systems, None, pairs):
            yield dict(
                cohort="funsd_pairs", model=model, protocol="local_crop", kind=kind,
                policy=scope_review.METHODS["word"] if score["method"] == "review" else "",
                **score,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    inputs = {str(x): digest(x) for x in (
        __file__, words.__file__, support.__file__, scope_review.__file__, word_literal.__file__,
    )}
    records = (r for model in MODELS for r in compare_fields(args, cfg, model, inputs))
    print(write_table(records, args.output), "paired comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
