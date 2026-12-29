#!/usr/bin/env python3
"""Replace an observed margin with real unrelated handwriting on an identical host."""

import argparse
from collections import defaultdict
import csv
import gc
from pathlib import Path

import torch
from PIL import Image

from run_hncd_config import load_config
from score_line_overlap import load_ink
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange as design
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions import line_prefilter, center_strip, border_ink, ruled_paper
from ocr_mech.metrics import margin_exchange as metrics


def prepare(args, bench, split, suite, inputs):
    links, labels = load_ink(args.alignment, split, args.source, inputs)
    protocol = "line_transfer" if split == "test" else "line_recheck"
    lock = read(Path("configs/datasets") / (protocol + ".lock.json"))
    path = bench / "evidence_lines" / (suite + ".jsonl")
    inputs[str(path)] = digest(path)
    if digest(path) != lock["manifests"][suite]:
        raise ValueError("Wrong input manifest")
    rows = read_rows(path)
    for r in rows:
        if labels[r["meta"]["row_index"]] != r["gt"]:
            raise ValueError("Wrong target label")
    edges = design.eligible(rows, links, bench)
    pairs = design.match(edges)
    print(split, len(edges), "target blocks", len(pairs), "matched pairs", flush=True)
    return pairs, {r["sample_id"]: r for r in rows}, links, labels


def read_image(bench, row):
    with Image.open(bench / row["image"]) as im:
        if pixel_hash(im) != row["pixel_sha256"]:
            raise ValueError("Changed image")
        return im.convert("RGB")


@torch.inference_mode()
def observe(ctx, bench, rows, target, donor):
    host = read_image(bench, rows[target.key])
    source = read_image(bench, rows[donor.key])
    views, debug = design.conditions(host, target, source, donor)
    batch = ctx.prepare(list(views.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("The processor assigned different grids to same-size views")
    reads = dict(zip(views, ctx.greedy(batch, limit=160), strict=True))
    return dict(reads=reads, **debug)


def measure(item, labels, links, target, donor):
    distractors = {donor.index}
    for row in (target, donor):
        distractors.update(d["donor"] for side, d in links[row.index].items() if side != row.side)
    excluded = [labels[k] for k in distractors if k not in (target.index, target.neighbor, donor.neighbor)]
    result = metrics.hits(
        item["reads"], labels[target.index], labels[target.neighbor], labels[donor.neighbor],
        excluded, target.side,
    )
    result.update({k: v for k, v in item.items() if k != "reads"})
    return result


def evaluate(cfg, args, bench, data, model, inputs):
    common = dict(
        seed=cfg["seed"], model=cfg["models"][model], runtime=cfg["runtime"],
        driver=digest(__file__), device=args.device,
        code=[digest(m.__file__) for m in (
            design, line_prefilter, center_strip, border_ink, ruled_paper
        )],
    )
    ctx = None
    for split, (pairs, rows, links, labels) in data.items():
        parts = defaultdict(list)
        for i, pair in enumerate(pairs):
            records = []
            for target, donor in (pair, pair[::-1]):
                path = args.output / split / model / (target.key + ".json")
                sig = dict(
                    common, host=target.state(), source=donor.state(),
                    pixels=[rows[k.key]["pixel_sha256"] for k in (target, donor)],
                )
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected frozen recognizer")
                    save(path, dict(protocol=sig, item=observe(ctx, bench, rows, target, donor)))
                saved = read(path)
                if saved["protocol"] != sig:
                    raise ValueError("The exchange or host changed")
                inputs[str(path)] = digest(path)
                records.append(measure(saved["item"], labels, links, target, donor))
            for group in ("all", pair[0].side):
                parts[group].append(records)
            if i % 5 == 0 or i == len(pairs) - 1:
                print(split, model, i + 1, "of", len(pairs), flush=True)
        for group, values in parts.items():
            for r in metrics.summarize(values):
                yield dict(split=split, model=model, side=group, **r)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    bench = Path(cfg["bench_root"])
    torch.manual_seed(cfg["seed"])
    inputs = {str(args.source): digest(args.source), "metrics": digest(metrics.__file__)}
    data = {
        split: prepare(args, bench, split, suite, inputs)
        for split, suite in (("test", "hwdb_test8"), ("recheck", "hwdb_recheck"))
    }
    table = [r for m in args.models for r in evaluate(cfg, args, bench, data, m, inputs)]
    out = args.output / "effects.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(out)))


if __name__ == "__main__":
    main()
