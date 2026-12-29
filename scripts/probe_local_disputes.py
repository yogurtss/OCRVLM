#!/usr/bin/env python3
"""Revisit nontrivial content disagreements in the 726-line development set."""

import argparse
import csv
import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from compare_span_rules import PREVIOUS
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.local_disputes import proposals, replay, views
from ocr_mech.metrics.dataset_scores import matrix_pair
from ocr_mech.metrics.evidence import measure


def inputs(root, model, hashes):
    def index(path):
        hashes[str(path)] = digest(path)
        return {r["sample_id"]: r for r in read_rows(path)}

    used = set()
    for suite in PREVIOUS:
        folder = root / suite / model
        manifest = index(folder.parent / "manifest.jsonl")
        base = index(folder / "baseline.jsonl")
        raw = index(folder / "scope_lines.jsonl")
        if used.intersection(manifest) or not manifest.keys() == base.keys() == raw.keys():
            raise ValueError("Unpaired pilot data")
        used.update(manifest)
        for k, row in manifest.items():
            yield row, base[k]["pred"], raw[k]


def run(args, cfg, model, reader, hashes):
    rows = list(inputs(args.matrix, model, hashes))
    path = args.cache / f"local-vlm-{model}-{args.device}.jsonl"
    if not args.cached:
        context = line_context(cfg["models"][model], cfg["runtime"], args.device)
        if any(p.requires_grad for p in context.model.parameters()):
            raise ValueError("Expected frozen decoder")
        with path.open("x", encoding="utf8") as f:
            for item, base, raw in rows:
                queries = list(proposals(base, raw))
                if not queries:
                    continue
                with Image.open(Path(cfg["bench_root"]) / item["image"]) as im:
                    for j, v in views(context, reader, im.convert("RGB"), raw, queries):
                        print(json.dumps(dict(id=item["sample_id"], j=j, v=v)), file=f, flush=True)
        del context
        gc.collect()
        torch.cuda.empty_cache()
    hashes[str(path)] = digest(path)
    with path.open(encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    lookup = {(r["id"], r["j"]): r["v"] for r in records}
    if len(lookup) != len(records):
        raise ValueError("Repeated local dispute")
    tests, counts, systems = defaultdict(list), defaultdict(int), defaultdict(dict)
    for item, base, raw in rows:
        k, source = item["sample_id"], item["source"]
        data = {j: lookup.pop((k, j)) for j, _ in proposals(base, raw)}
        counts[source] += len(data)
        tests[source].append(item)
        systems["baseline"][k] = dict(pred=base)
        for name, pred in replay(base, raw, data).items():
            systems[name][k] = dict(pred=pred)
    if lookup:
        raise ValueError("Unexpected local scores")
    contrasts = [("baseline", k, True) for k in systems if k != "baseline"]
    contrasts.extend(("scope_lines", k, True) for k in ("local", "average", "plus"))
    for source, cases in tests.items():
        for result in measure(cases, systems, matrix_pair, contrasts):
            yield dict(model=model, disagreements=counts[source], **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = None if args.cached else LineCTC(cfg["optional_methods"]["scope_lines"]["root"], args.device)
    hashes = {}
    results = [r for model in args.models for r in run(args, cfg, model, reader, hashes)]
    archive = args.output.with_suffix(".inputs.json")
    if archive.exists() and hashes != read(archive):
        raise ValueError("Different inputs from earlier summary")
    save(archive, hashes)
    with args.output.open("w", encoding="utf8", newline="") as out:
        columns = dict.fromkeys(k for result in results for k in result)
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
