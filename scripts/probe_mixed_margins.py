#!/usr/bin/env python3
"""Do crossed handwritten margins lead to mixed sources in free greedy continuations?"""

from __future__ import annotations

import argparse
import gc
from collections import defaultdict
from pathlib import Path

import torch

import probe_margin_exchange as exchange
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange, margin_halves
from ocr_mech.metrics import mixed_margins as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table


@torch.inference_mode()
def free(ctx, bench, rows, a, b):
    host, donor = (exchange.read_image(bench, rows[obj.key]) for obj in (a, b))
    views = margin_halves.crossed(host, a, donor, b)
    batch = ctx.prepare(list(views.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Same-size crossed views need the same grid")
    return dict(zip(views, ctx.greedy(batch, limit=160), strict=True))


def audit(current, old, labels, links, a, b):
    excluded = {a.index, b.index}
    for target in (a, b):
        excluded.update(
            item["donor"] for side, item in links[target.index].items() if side != target.side
        )
    for size in (4, 3):
        yield size, metrics.observations(
            current, old, labels[a.neighbor], labels[b.neighbor],
            [labels[k] for k in excluded], size,
        )


def run(args, cfg, data, pinned, inputs, model):
    bench = Path(cfg["bench_root"])
    ctx = None
    for split, (pairs, rows, links, labels) in data.items():
        values = defaultdict(list)
        for i, pair in enumerate(pairs):
            both = defaultdict(list)
            for a, b in (pair, pair[::-1]):
                relative = Path(split, model, a.key + ".json")
                past = args.exchange / relative
                previous = read(past)
                inputs[str(past)] = digest(past)
                expected = dict(
                    seed=cfg["seed"], model=cfg["models"][model], runtime=cfg["runtime"],
                    device=args.device, host=a.state(), source=b.state(),
                    pixels=[rows[k.key]["pixel_sha256"] for k in (a, b)],
                )
                if pinned[str(past)] != inputs[str(past)] or any(
                    previous["protocol"][k] != v for k, v in expected.items()
                ):
                    raise ValueError("Different original pair, model or earlier observations")
                sig = dict(
                    previous=inputs[str(past)], driver=digest(__file__),
                    implementation=[digest(m.__file__) for m in (
                        exchange, margin_exchange, margin_halves
                    )], **expected,
                )
                path = args.output / relative
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Require frozen model")
                    save(path, dict(protocol=sig, reads=free(ctx, bench, rows, a, b)))
                item = read(path)
                inputs[str(path)] = digest(path)
                if item["protocol"] != sig:
                    raise ValueError("Changed mixed margin protocol")
                for size, scores in audit(item["reads"], previous["item"]["reads"], labels, links, a, b):
                    both[size].append(scores)
            for size, records in both.items():
                for group in ("all", pair[0].side):
                    values[group, size].append(records)
            if i % 5 == 0 or i + 1 == len(pairs):
                print(model, split, i + 1, "of", len(pairs), flush=True)
        for (side, size), observations in values.items():
            for row in metrics.summarize(observations):
                yield dict(split=split, model=model, side=side, size=size, **row)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--exchange", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    lock = args.exchange / "effects.inputs.json"
    pinned = read(lock)["inputs"]
    inputs = {str(p): digest(p) for p in (lock, args.source, metrics.__file__)}
    if pinned[str(args.source)] != inputs[str(args.source)]:
        raise ValueError("Registration source changed")
    data = {
        split: exchange.prepare(args, Path(cfg["bench_root"]), split, suite, inputs)
        for split, suite in (("test", "hwdb_test8"), ("recheck", "hwdb_recheck"))
    }
    if [len(pairs) for pairs, *_ in data.values()] != [32, 23]:
        raise ValueError("Expected both complete locked groups")
    scores = (row for model in args.models for row in run(args, cfg, data, pinned, inputs, model))
    out = args.output / "effects.csv"
    print(write_table(scores, out), "mixed margin results")
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(out)))


if __name__ == "__main__":
    main()
