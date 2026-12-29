#!/usr/bin/env python3
"""Stress-test previously measured fragment hits against stricter evidence criteria."""

from __future__ import annotations

import argparse
from pathlib import Path

from evidence_ctc import load_control
from probe_margin_exchange import measure, prepare
from score_best_substring import DIRECT, FILTERS
from score_dataset_metrics import matrix_data
from score_line_anchors import BATCH
from score_line_overlap import SUITES, load_ink
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import match_specificity as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table


def natural(args, inputs):
    links, labels = load_ink(args.alignment, args.split, args.source, inputs)
    batch = BATCH[args.split]
    methods = ("baseline", "cover_lines", "ctc_only", *DIRECT[batch])
    if not args.early:
        methods += FILTERS
    folder = args.root / batch
    covered = set()
    for suite in SUITES[args.split]:
        pp6 = load_control(folder / suite, inputs)
        if not pp6:
            raise ValueError("Missing independent read")
        shared = None
        for model in MODELS:
            rows, systems = matrix_data(folder, model, [suite], args.bench, inputs)
            if shared is not None and rows != shared:
                raise ValueError("Different sample lists")
            shared = rows
            systems["ctc_only"] = pp6
            for method in methods:
                for r in metrics.natural(rows, systems[method], links, labels):
                    yield dict(source="natural", suite=suite, model=model, method=method, **r)
        unique = {r["meta"]["row_index"] for r in shared}
        if len(unique) != len(shared) or unique & covered:
            raise ValueError("Repeated original row")
        covered.update(unique)
    if covered != set(links):
        raise ValueError("Registration coverage mismatch")


def exchange(args, inputs):
    repo = args.root / "exchange"
    lock = repo / "effects.inputs.json"
    inputs[str(lock)] = digest(lock)
    parent = read(lock)
    if parent["output_sha256"] != digest(repo / "effects.csv"):
        raise ValueError("Modified parent scores")
    pinned = parent["inputs"]
    suite = SUITES[args.split][0]
    hashes = {str(args.source): digest(args.source)}
    pairs, _, links, labels = prepare(args, args.bench, args.split, suite, hashes)
    if any(pinned.get(k) != v for k, v in hashes.items()):
        raise ValueError("Registration input changed")
    inputs.update(hashes)
    for model in MODELS:
        results = []
        for pair in pairs:
            group = []
            for a, b in (pair, pair[::-1]):
                path = repo / args.split / model / (a.key + ".json")
                inputs[str(path)] = digest(path)
                if inputs[str(path)] != pinned[str(path)]:
                    raise ValueError("Different margin prediction")
                data = read(path)
                proto = data["protocol"]
                if proto["host"] != a.state() or proto["source"] != b.state():
                    raise ValueError("Different exchange direction")
                item = data["item"]
                previous = measure(item, labels, links, a, b)["items"]
                other = {b.index}
                for row in (a, b):
                    other.update(v["donor"] for k, v in links[row.index].items() if k != row.side)
                other.difference_update({a.index, a.neighbor, b.neighbor})
                group.append(
                    metrics.direction(
                        item["reads"],
                        previous,
                        labels[a.index],
                        labels[a.neighbor],
                        labels[b.neighbor],
                        [labels[i] for i in other],
                    )
                )
            results.append(group)
        for r in metrics.exchanged(results):
            yield dict(source="exchange", suite=suite, model=model, method="exchange", **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--split", choices=BATCH, required=True)
    parser.add_argument("--early", action="store_true", help="Only before direct filters exist")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {str(p): digest(p) for p in (__file__, metrics.__file__, args.source)}
    results = list(natural(args, inputs))
    if args.split in ("test", "recheck"):
        results.extend(exchange(args, inputs))
    print(write_table(results, args.output), "specificity checks")
    save(
        args.output.with_suffix(".inputs.json"),
        dict(
            inputs=inputs,
            output_sha256=digest(args.output),
            early=args.early,
        ),
    )


if __name__ == "__main__":
    main()
