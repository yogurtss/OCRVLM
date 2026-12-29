#!/usr/bin/env python3
"""Test single-image source swaps and the conditional response to partial edits."""

from argparse import ArgumentParser
import gc
from pathlib import Path

import torch

import probe_margin_exchange as exchange
import probe_pixel_support as support
from run_hncd_config import load_config
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange
from ocr_mech.interventions import spatial_contrast
from ocr_mech.metrics import local_sites as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import (
    line_cursor, local_sites, margin_continuation, pixel_support, stop_probe,
)


def evaluate(args, cfg, model, inputs, expected, prior, sources):
    root = Path(cfg["bench_root"])
    code = [line_cursor, local_sites, margin_continuation, pixel_support, stop_probe, context_lines,
            context_paddle, margin_exchange, spatial_contrast]
    parameters = dict(
        device=args.device, driver=digest(__file__), seed=cfg["seed"], runtime=cfg["runtime"],
        model=cfg["models"][model], code=[digest(k.__file__) for k in code],
    )
    ctx, maps = None, {}
    for split, (pairs, rows, links, labels) in sources.items():
        details = []
        for i, pair in enumerate(pairs):
            reverse = []
            for target, donor in (pair, pair[::-1]):
                file = Path(split, model, target.key + ".json")
                src = args.reference / file
                old = support.previous(src, cfg, model, rows, target, donor, expected, inputs)
                earlier = args.batch / file
                inputs[str(earlier)] = digest(earlier)
                if prior.get(str(earlier)) != inputs[str(earlier)]:
                    raise ValueError("Unrecognized batched predictions")
                previous = read(earlier)
                if previous["protocol"]["original"] != inputs[str(src)]:
                    raise ValueError("Batched prediction used different pixels")
                batched = previous["result"]["reads"]
                sig = dict(parameters, prior=inputs[str(earlier)])
                path = args.output / file
                if not path.exists() and not args.cached:
                    if ctx is None:
                        ctx = context_lines.line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(v.requires_grad for v in ctx.model.parameters()):
                            raise ValueError("Expected frozen OCR in eval mode")
                    views, checks = margin_exchange.conditions(
                        exchange.read_image(root, rows[target.key]), target,
                        exchange.read_image(root, rows[donor.key]), donor,
                    )
                    if any(old[k] != v for k, v in checks.items()):
                        raise ValueError("Different swapped margin")
                    result, tensors = local_sites.free(ctx, views["original"], views["swapped"], maps)
                    result["paths"] = local_sites.given_history(
                        ctx, tensors, labels[target.index], labels[target.neighbor],
                        labels[donor.neighbor], target.side,
                    )
                    del tensors
                    save(path, dict(protocol=sig, result=result))
                cached = read(path)
                if cached["protocol"] != sig:
                    raise ValueError(f"Different intervention at {path}")
                inputs[str(path)] = digest(path)
                r = cached["result"]

                def matches(reads):
                    merged = {"reads": {**old["reads"], **reads}}
                    return exchange.measure(merged, labels, links, target, donor)["items"]

                r["effects"] = metrics.free_effects(r["reads"], matches(r["reads"]), batched, matches(batched))
                reverse.append(r)
            details.append(reverse)
            print(model, split, i + 1, "of", len(pairs), flush=True)
        for record in metrics.summarize(details):
            yield dict(model=model, split=split, **record)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main(args):
    if (args.limit is not None and args.limit <= 0) or len(set(args.models)) != len(args.models):
        raise ValueError("Invalid sample count or duplicate models")
    if args.output.resolve() in {args.batch.resolve(), args.reference.resolve()}:
        raise ValueError("Use an independent directory")
    manifest = args.batch / "effects.inputs.json"
    cutoff = read(manifest)
    if cutoff["output"] != digest(args.batch / "effects.csv"):
        raise ValueError("Invalid original batch scores")
    paths = (manifest, __file__, metrics.__file__, args.config, support.__file__, exchange.__file__)
    inputs = {str(p): digest(p) for p in paths}
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    expected, sources = support.scored_sources(args, Path(cfg["bench_root"]), inputs)
    output = args.output / ("pilot.csv" if args.limit else "effects.csv")
    scores = (
        r for model in args.models
        for r in evaluate(args, cfg, model, inputs, expected, cutoff["inputs"], sources)
    )
    print(write_table(scores, output), "measurements")
    save(output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--cached", action="store_true")
    main(parser.parse_args())
