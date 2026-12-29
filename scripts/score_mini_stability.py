#!/usr/bin/env python3
"""Check how dependent each directly measured mini gain is on its source groups."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction
from math import isclose, lcm
from pathlib import Path

from benchmark_frozen_mini import fingerprint, roster
from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import document_id
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate, matrix_pair
from ocr_mech.metrics.mini_cases import LOCAL, evaluate_cases
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.report.evidence_tables import MODELS, write_table


def grouped_gain(before, after, metric, *, document=False):
    """Keep each metric's denominator and make a positive effect a gain."""
    if metric in {"cer", "text_edit", "formula_edit"}:
        sign = -1
    elif metric in {"teds", "visible_rate"}:
        sign = 1
    else:
        raise ValueError("Unknown mini metric")
    grouped = defaultdict(Fraction)
    weights = defaultdict(int)
    for (g, a, n), (h, b, m) in zip(before, after, strict=True):
        if not g or g != h or n != m or not n > 0:
            raise ValueError("Unpaired metric units")
        key = document_id(g) if document else g
        grouped[key] += sign * (Fraction(float(b)) - Fraction(float(a)))
        weights[key] += n
    if len(grouped) < 2:
        raise ValueError("Deletion requires two or more source groups")
    total, size = sum(grouped.values()), sum(weights.values())
    leave = [(total - v) / (size - weights[k]) for k, v in grouped.items()]
    scale = lcm(*(v.denominator for v in grouped.values()))
    p = exchange([int(v * scale) for v in grouped.values()])
    return dict(
        sources=len(grouped), units=len(before), denominator=size, gain=float(total / size),
        positive=sum(v > 0 for v in grouped.values()), negative=sum(v < 0 for v in grouped.values()),
        tied=sum(not v for v in grouped.values()), min_leave_one_out=float(min(leave)),
        max_leave_one_out=float(max(leave)), leave_positive=sum(v > 0 for v in leave),
        leave_tied=sum(not v for v in leave), leave_negative=sum(v < 0 for v in leave),
        exact=p,
    )


def entries(directory, receipts, model, requests):
    def result(req, case):
        file = directory / model / req / f"{case.index:03d}.json"
        record = read(file)
        who = record["identity"]
        row = record["result"]
        if (digest(file) != receipts[str(file)] or fingerprint(row) != record["digest"]
                or (who["key"], who["scope"], who["request"]) != (case.key, case.kind, req)
                or row["model"] != model):
            raise ValueError(f"Unexpected mini input at {file}")
        return row

    data = {"baseline": {}, "revised": {}}
    for c in requests:
        item = result("revised", c)
        native = result("baseline", c)["pred"] if c.kind == "line" else item["original"]
        data["baseline"][c.key] = {"pred": native}
        data["revised"][c.key] = {"pred": item["pred"]}
    return data


def contrast(part, values, model, summary, upstream):
    source, task = part[0]["source"], part[0]["task"]
    name = (DATASETS | LOCAL)[source]
    document = name in (OMNI, REAL)
    scorer = upstream if document else matrix_pair
    calc = evaluate_cases if source in LOCAL else evaluate
    observed = {}
    for policy in ["baseline", "revised"]:
        stats, _, units = calc(part, values[policy], scorer)
        saved = summary[model, name, task, policy]
        metric = stats["metric"]
        if (not all(str(stats[k]) == saved[k] for k in ["metric", "n", "groups"])
                or not isclose(stats[metric], float(saved[metric]), rel_tol=0, abs_tol=1e-13)):
            raise ValueError(f"Disagrees with direct metrics for {name}/{model}/{task}/{policy}")
        observed[policy] = units
    effect = grouped_gain(observed["baseline"], observed["revised"], metric, document=document)
    direction = 1 if metric in {"visible_rate", "teds"} else -1
    if not isclose(effect["gain"], direction * float(saved["delta"]), rel_tol=0, abs_tol=1e-13):
        raise ValueError("Group totals do not recover the mini effect")
    return dict(model=model, dataset=name, task=task, metric=metric, n=len(part),
                groups=int(saved["groups"]), changed=int(saved["changed"]),
                wins=int(saved["wins"]), losses=int(saved["losses"]), **effect)


def summarize(args):
    src = args.direct / "scores.csv"
    note = src.with_suffix(".inputs.json")
    manifest = read(note)
    if digest(src) != manifest["output"] or manifest["revisions"] != REVISIONS:
        raise ValueError("The direct run or metric revision changed")
    with src.open(newline="", encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    summary = {(r["model"], r["dataset"], r["task"], r["method"]): r for r in rows}
    if len(rows) != 60 or len(summary) != len(rows):
        raise ValueError("Expected all mini scores")
    inputs = {}
    samples, requests = roster(args.bench, inputs)
    if any(manifest["inputs"][k] != v for k, v in inputs.items()):
        raise ValueError("The direct run used another selection")
    batches = defaultdict(list)
    for r in samples:
        batches[r["source"], r["task"]].append(r)
    if len(batches) != 10:
        raise ValueError("Unexpected mini strata")
    upstream = upstream_pairs(args.upstream_root)
    rows = []
    for model in MODELS:
        data = entries(args.direct, manifest["inputs"], model, requests)
        rows.extend(contrast(part, data, model, summary, upstream) for part in batches.values())
    if len(rows) != 30:
        raise ValueError("Expected thirty adjusted comparisons")
    p_values = [r.pop("exact") for r in rows]
    for row, p, q in zip(rows, p_values, holm(p_values), strict=True):
        row.update(p_exact=str(p), p=float(p), p_holm=float(q))
    print(write_table(rows, args.output), "group sensitivity checks")
    inputs.update({str(path): digest(path) for path in (src, note, __file__)})
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--output", type=Path, required=True)
    summarize(parser.parse_args())
