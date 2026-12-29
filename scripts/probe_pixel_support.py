#!/usr/bin/env python3
"""Trace actual adjacent-line words to visual sites after matched pixel swaps."""

import argparse
from collections import defaultdict
import gc
from pathlib import Path

import torch

import probe_margin_exchange as experiment
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange as design
from ocr_mech.metrics import margin_exchange, pixel_support as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import free_routes, pixel_support, stop_probe, stop_routes


def scored_sources(args, bench, inputs):
    manifest = args.reference / "effects.inputs.json"
    info = read(manifest)
    inputs[str(manifest)] = digest(manifest)
    if info["output_sha256"] != digest(args.reference / "effects.csv"):
        raise ValueError("Expected the original exchange summary")
    expected = info["inputs"]
    sources = {}
    for split, suite, count in (("test", "hwdb_test8", 32), ("recheck", "hwdb_recheck", 23)):
        hashes = {str(args.source): digest(args.source), "metrics": digest(margin_exchange.__file__)}
        pairs, rows, links, labels = experiment.prepare(args, bench, split, suite, hashes)
        if len(pairs) != count or any(expected.get(k) != v for k, v in hashes.items()):
            raise ValueError("Expected the original pairs and matching inputs")
        inputs.update(hashes)
        sources[split] = (pairs[:args.limit], rows, links, labels)
    return expected, sources


def previous(path, cfg, model, rows, target, donor, expected, inputs):
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != expected.get(str(path)):
        raise ValueError(f"Unrecognized source experiment {path}")
    saved = read(path)
    original = saved["protocol"]
    if (
        original["model"] != cfg["models"][model]
        or original["seed"] != cfg["seed"]
        or original["runtime"] != cfg["runtime"]
        or original["driver"] != digest(experiment.__file__)
        or original["code"][0] != digest(design.__file__)
        or original["host"] != target.state()
        or original["source"] != donor.state()
        or original["pixels"] != [rows[k.key]["pixel_sha256"] for k in (target, donor)]
    ):
        raise ValueError(f"Different input or model in {path}")
    return saved["item"]


def evaluate(args, cfg, model, expected, sources, inputs):
    bench = Path(cfg["bench_root"])
    context, maps = None, {}
    for split, (pairs, rows, links, labels) in sources.items():
        groups = defaultdict(list)
        for i, pair in enumerate(pairs):
            outcomes = []
            for target, donor in (pair, pair[::-1]):
                file = Path(split, model, target.key + ".json")
                reference = args.reference / file
                earlier = previous(reference, cfg, model, rows, target, donor, expected, inputs)
                signature = dict(
                    original=inputs[str(reference)], device=args.device, driver=digest(__file__),
                    code=[digest(m.__file__) for m in (pixel_support, free_routes, stop_probe, stop_routes)],
                )
                path = args.output / file
                if not path.exists() and not args.cached:
                    if context is None:
                        context = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if context.model.training or any(p.requires_grad for p in context.model.parameters()):
                            raise ValueError("Expected a frozen recognizer")
                    host = experiment.read_image(bench, rows[target.key])
                    src = experiment.read_image(bench, rows[donor.key])
                    views, checks = design.conditions(host, target, src, donor)
                    if any(earlier[k] != v for k, v in checks.items()):
                        raise ValueError("Exchange geometry has changed")
                    result = pixel_support.measure(context, views, maps)
                    save(path, dict(protocol=signature, result=result))
                saved = read(path)
                if saved["protocol"] != signature:
                    raise ValueError(f"Stale run {path}")
                inputs[str(path)] = digest(path)
                result = saved["result"]
                # Supply earlier controls only to the common donor matcher. All scored
                # endpoints and hybrids below must come from this experiment's own batch.
                matched = experiment.measure(
                    {"reads": {**earlier["reads"], **result["reads"]}},
                    labels, links, target, donor,
                )
                outcomes.append(metrics.record(result, matched["items"], earlier["reads"]))
            for group in ("all", pair[0].side):
                groups[group].append(outcomes)
            print(model, split, i + 1, "of", len(pairs), flush=True)
        for group, data in groups.items():
            for row in metrics.summarize(data):
                yield dict(split=split, model=model, side=group, **row)
    del context
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--limit", type=int, help="Pilot pairs per split")
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or len(set(args.models)) != len(args.models):
        parser.error("Expected a positive pilot size and distinct models")
    if args.output.resolve() == args.reference.resolve():
        parser.error("Keep reference and intervention separate")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(k): digest(k) for k in (__file__, args.config, metrics.__file__)}
    expected, sources = scored_sources(args, Path(cfg["bench_root"]), inputs)
    out = args.output / ("pilot.csv" if args.limit else "effects.csv")
    scores = (
        row for model in args.models for row in evaluate(args, cfg, model, expected, sources, inputs)
    )
    print(write_table(scores, out), "measurements")
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(out)))


if __name__ == "__main__":
    main()
