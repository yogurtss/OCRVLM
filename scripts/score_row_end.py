#!/usr/bin/env python3
"""Check the same last-line rule on all previous full paragraphs including ordinary text."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

import row_end
from run_hncd_config import load_config
from score_distributed import manifests
import score_expanded_words as previous
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


METHODS = ("text_only", "end_guard")


def check(image, item):
    texts = item["texts"]
    raw = texts[previous.PARENT]
    new = row_end.protect(image, raw)
    return dict(texts=dict(
        baseline=texts["baseline"], spaced_check=raw, text_only=new["text_only"],
        end_guard=new["pred"],
    ))


def run(args):
    base = args.root / "expanded"
    meta = base / "inputs.json"
    history = read(meta)
    inputs = {str(f): digest(f) for f in (meta, __file__, row_end.__file__, previous.__file__)}

    def verified(path):
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != history["inputs"][str(path)]:
            raise ValueError(f"Prior observations changed at {path}")
        return path

    pairs = upstream_pairs(args.upstream_root)
    ref = args.root / "distributed/scores.csv"
    sidecar = ref.parent / "summary.inputs.json"
    inputs.update({str(f): digest(f) for f in (ref, sidecar)})
    if read(sidecar)["outputs"]["scores.csv"] != digest(ref):
        raise ValueError("Changed reference")
    remaining = previous.references(ref)
    manifest = read(verified(base / "plan.json"))
    bench = Path(load_config(verified(args.config))["bench_root"])
    panels = {g: manifests(args.root, bench, g, verified) for g in manifest["panels"]}
    scores, total = [], []
    for model in MODELS:
        source = read(verified(base / model / "blocks.json"))
        if source.keys() != manifest["images"].keys() or len(source) != 876:
            raise ValueError("Expected all distinct images")
        data = {}
        counts = Counter()
        for stamp, filename in manifest["images"].items():
            if digest(verified(Path(filename))) != stamp:
                raise ValueError("Unexpected image identifier")
            with Image.open(filename) as fp:
                data[stamp] = check(fp, source[stamp])
            texts = data[stamp]["texts"]
            for name in METHODS:
                counts[name] += texts[name] != texts[previous.PARENT]
        total.append(dict(model=model, n=len(data), **counts))
        for group, rows in panels.items():
            items = {r["sample_id"]: data[manifest["panels"][group][r["sample_id"]]] for r in rows}
            for result in previous.summarize(group, rows, items, pairs, METHODS, "end_guard"):
                entry = dict(model=model, **result)
                previous.reconcile(entry, remaining)
                scores.append(entry)
    if remaining:
        raise ValueError("Missing controls")
    previous.adjusted(scores)
    output = {}
    for name, table in [("paragraphs", scores), ("changes", total)]:
        path = args.output / (name+".csv")
        print(write_table(table, path), name)
        output[str(path)] = digest(path)
    save(args.output / "paragraphs.inputs.json", dict(
        inputs=inputs, outputs=output, revisions=REVISIONS,
    ))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/row-end"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    run(cli.parse_args())
