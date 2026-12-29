#!/usr/bin/env python3
"""Compare conditional donor hits while keeping the searched text fixed in a pair."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image

from evidence_ctc import load_control
from score_dataset_metrics import matrix_data
from score_ink_visibility import payloads
from score_line_overlap import SUITES, load_ink
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.metrics import same_passage
from ocr_mech.metrics.ink_visibility import visibility
from ocr_mech.report.evidence_tables import MODELS, write_table

FOLDERS = {"test": "transfer", "recheck": "recheck", "grid": "grid"}
METHODS = ("baseline", "cover_lines", "ctc_only", "line_prefilter", "filtered_fields")
SPECS = ((12, False), (8, False), (16, False), (12, True))


def inputs_for_match(args, inputs):
    links, texts, source_rows = {}, {}, {}
    for split in FOLDERS:
        relations, labels = load_ink(args.root / "alignment", split, args.source, inputs)
        if relations.keys() & links.keys():
            raise ValueError("Repeated target image across waves")
        if any(texts[i] != labels[i] for i in texts.keys() & labels.keys()):
            raise ValueError("Conflicting labels for the same file index")
        links.update(relations)
        texts.update(labels)
        for suite in SUITES[split]:
            path = args.bench / "evidence_lines" / (suite + ".jsonl")
            inputs[str(path)] = digest(path)
            for row in read_rows(path):
                i = row["meta"]["row_index"]
                if i in source_rows or i not in relations or row["gt"] != texts[i]:
                    raise ValueError("Pairing requires exact target identities and annotations")
                source_rows[i] = row
    if set(source_rows) != set(links):
        raise ValueError("Incomplete registration")
    targets = {i for i, edges in links.items() if edges}
    donors = {e["donor"] for edges in links.values() for e in edges.values()}
    raw = payloads(args.source, targets | donors)
    result = []
    for i, edges in links.items():
        if not edges:
            continue
        with Image.open(io.BytesIO(raw[i])) as image:
            if source_rows[i]["pixel_sha256"] != pixel_hash(image):
                raise ValueError("Registration used a different image")
            shape = image.height, image.width
        for side, edge in edges.items():
            opposite = "below" if side == "above" else "above"
            j = edge["donor"]
            with Image.open(io.BytesIO(raw[j])) as src:
                ink = visibility(src.convert("L"), shape, edge["affine"], 0.20)["ink"]
            result.append(same_passage.Edge(i, j, side, ink, edges.get(opposite, {}).get("donor")))
    return result, texts, source_rows


def all_reads(args, model, targets, inputs):
    result = {name: {} for name in METHODS}
    for split, folder in FOLDERS.items():
        matrix = args.root / folder
        for suite in SUITES[split]:
            if digest(matrix / suite / "manifest.jsonl") != inputs[str(
                args.bench / "evidence_lines" / (suite + ".jsonl")
            )]:
                raise ValueError(f"Matrix changed at {suite}")
            rows, systems = matrix_data(matrix, model, [suite], args.bench, inputs)
            systems["ctc_only"] = load_control(matrix / suite, inputs)
            keys = {r["sample_id"] for r in rows}
            for name in METHODS:
                if not systems.get(name) or set(systems[name]) != keys:
                    raise ValueError(f"Incomplete direct predictions at {suite}/{model}/{name}")
                for row in rows:
                    i = row["meta"]["row_index"]
                    if i in result[name] or row != targets[i]:
                        raise ValueError("Unexpected pairing")
                    result[name][i] = systems[name][row["sample_id"]]["pred"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--plan", type=Path, required=True, help="Check or save image IDs only")
    p.add_argument("--output", type=Path, help="If set, require an existing plan before scoring")
    args = p.parse_args()
    inputs = {str(args.source): digest(args.source), "metrics": digest(same_passage.__file__)}
    edges, texts, targets = inputs_for_match(args, inputs)
    design, planned = [], []
    for width, distinct in SPECS:
        count, pairs = same_passage.match(edges, texts, width, distinct_blocks=distinct)
        settings = dict(width=width, distinct_blocks=distinct, candidates=count)
        design.append((settings, pairs))
        roster = [[t.high.target, t.high.donor, t.low.target, t.low.donor, t.high.side] for t in pairs]
        planned.append(dict(**settings, ids=roster))
        print(width, distinct, count, len(pairs), flush=True)
    if args.plan.exists():
        if planned != read(args.plan):
            raise ValueError("Pair selection changed")
    elif args.output:
        p.error("First save the roster without reading the outputs")
    else:
        save(args.plan, planned)
    if not args.output:
        return
    if args.plan.resolve() == args.output.resolve():
        p.error("Do not overwrite the selection")
    inputs[str(args.plan)] = digest(args.plan)
    inputs["driver"] = digest(__file__)
    results = []
    for model in MODELS:
        for name, preds in all_reads(args, model, targets, inputs).items():
            for settings, pairs in design:
                item = same_passage.compare(pairs, preds, texts)
                results.append(dict(**settings, model=model, method=name, **item))
    print(write_table(results, args.output), "matched comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    main()
