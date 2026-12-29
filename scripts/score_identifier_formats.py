#!/usr/bin/env python3
"""Re-evaluate the stored native scans with marker spelling as a controlled factor."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import fmean

from probe_line_identifiers import select
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import identifier_parser
from ocr_mech.metrics.line_identifiers import pair_scores
from ocr_mech.metrics.paired_identifiers import evaluate_pair
from ocr_mech.metrics.stop_probe import _estimate


def variants(item, labels):
    result = {}
    for k, native in item["native"].items():
        if k in ("home", "swapped"):
            text = identifier_parser.standardize(native["pred"], labels)
            result[k] = dict(native, pred=text)
        else:
            result[k] = native
    return dict(item, native=result)


def results(item, pair, labels, registered):
    if registered:
        if item["id"] != pair["sample_id"] or pair["gt"] != "\n".join(
            [pair["meta"]["first"], pair["meta"]["second"]]
        ):
            raise ValueError("Unexpected registered pair")
        targets = (pair["meta"]["first"], pair["meta"]["second"])
        old = evaluate_pair(item, labels, targets)
        new = evaluate_pair(variants(item, labels), labels, targets)
    else:
        if item["ids"] != [r["sample_id"] for r in pair]:
            raise ValueError("Unexpected pair order")
        old = pair_scores(item, pair, labels)
        alternatives = {k: variants(t, labels) for k, t in item["trials"].items()}
        new = pair_scores(dict(item, trials=alternatives), pair, labels)
    return {
        (role, metric, method): value
        for view, source in (("literal", old), ("flexible", new))
        for (role, cond, metric), value in source.items()
        if role in {"top", "bottom", "balanced", "page"}
        and cond
        in (
            {"scan", "prefix_cut", "lines", "split", "cropped", "masked"}
            if view == "literal"
            else {"scan"}
        )
        for method in [view if cond == "scan" else cond]
    }


def effects(args, inputs):
    registered = args.group == "registered"
    if registered:
        path = args.bench / "double_rows/double_merged.jsonl"
        lock = read("configs/datasets/double_rows.lock.json")["double_merged"]
        if digest(path) != lock["sha256"]:
            raise ValueError("Mismatched natural source")
        pairs, digits = read_rows(path), "69"
    else:
        pairs, digits, _ = select(args.bench, args.group)
    labels = [f"[{d}]" for d in digits]
    hashes = read(args.root / "inputs.json")
    for model in ("paddle18", "paddle16", "ovis"):
        scores = []
        for j, pair in enumerate(pairs):
            record = args.root / model / f"{j:03d}.json"
            if digest(record) != hashes[str(record)]:
                raise ValueError("Stored scan differs from original")
            inputs[str(record)] = digest(record)
            data = read(record)
            if data["protocol"]["labels"] != labels:
                raise ValueError("Unexpected labels")
            scores.append(results(data["item"], pair, labels, registered))
        for role, metric, method in sorted(scores[0]):
            if method != "flexible":
                continue
            for ref in ("", "literal", "prefix_cut", "lines", "split", "cropped", "masked"):
                if ref and (role, metric, ref) not in scores[0]:
                    continue
                series = [q[role, metric, "flexible"] for q in scores]
                values = [q[role, metric, ref] if ref else 0.0 for q in scores]
                delta = [a - b for a, b in zip(series, values, strict=True)]
                yield dict(
                    group=args.group,
                    model=model,
                    n=len(pairs),
                    role=role,
                    metric=metric,
                    method=method,
                    reference=ref,
                    score=fmean(series),
                    before=fmean(values) if ref else "",
                    **_estimate(delta),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--group", choices=("validation", "transfer", "registered"), required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {"driver": digest(__file__), "parser": digest(identifier_parser.__file__)}
    rows = list(effects(args, inputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(rows), "comparisons")
