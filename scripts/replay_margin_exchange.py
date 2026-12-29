#!/usr/bin/env python3
"""Run single-image reflection controls and separate decoder-API drift from batch effects."""

from argparse import ArgumentParser
import gc
from pathlib import Path

import torch

import probe_glyph_calibration as original
import probe_margin_exchange as exchange
import probe_pixel_support as support
from run_hncd_config import load_config
from score_public_mini import paired
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.data import margin_exchange
from ocr_mech.interventions import spatial_contrast
from ocr_mech.metrics import exchange_replay as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import local_sites


@torch.inference_mode()
def generate(ctx, images, checks, single):
    reads, api = {}, {}
    for key in ("original", "swapped"):
        batch = ctx.prepare([images[key]], "text")
        api[key] = next(ctx.greedy(batch, limit=160))
    for key in ("blank", "reflected", "swapped_reflected", "original_filtered", "swapped_filtered"):
        source = key.removesuffix("_filtered")
        if source != key and not checks[source + "_masked"]:
            if images[key].tobytes() != images[source].tobytes():
                raise ValueError("Unexpected change to the retained image")
            reads[key] = single[source]
        else:
            reads[key] = local_sites.native(ctx, ctx.prepare([images[key]], "text"), 160)
    return dict(extra=reads, api=api)


def checked(path, index, inputs):
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != index.get(str(path)):
        raise ValueError("Reference run changed")
    return read(path)


def check_matrix(args, cfg, model, split, rows, inputs):
    folder = args.root / ("transfer/hwdb_test8" if split == "test" else "recheck/hwdb_recheck")
    manifest, raw, weights = original.original(cfg, folder, model, inputs)
    if {r["sample_id"]: r for r in manifest} != rows:
        raise ValueError("Different examples in the behavior matrix")
    file = folder / model / "line_prefilter.jsonl"
    inputs[str(file)] = digest(file)
    spec = file.with_name("run.json")
    inputs[str(spec)] = digest(spec)
    if read(spec)["methods"]["line_prefilter"] != cfg["optional_methods"]["line_prefilter"]:
        raise ValueError("Different prefilter")
    return raw, paired(file, manifest), weights


def evaluate(args, cfg, model, inputs, expected, prior, sources):
    root = Path(cfg["bench_root"])
    params = dict(
        model=cfg["models"][model], runtime=cfg["runtime"], seed=cfg["seed"],
        driver=digest(__file__), device=args.device, code=[digest(m.__file__) for m in (
            local_sites, context_lines, context_paddle, margin_exchange, spatial_contrast
        )],
    )
    ctx = None
    for split, (pairs, rows, links, labels) in sources.items():
        raw, filtered, weights = check_matrix(args, cfg, model, split, rows, inputs)
        records = []
        for i, pair in enumerate(pairs):
            group = []
            for target, donor in (pair, pair[::-1]):
                key = target.key
                file = Path(split, model, key + ".json")
                src = args.reference / file
                old = support.previous(src, cfg, model, rows, target, donor, expected, inputs)
                features = checked(args.batch / file, prior, inputs)
                endpoints = checked(args.single / file, prior, inputs)
                if features["protocol"]["original"] != inputs[str(src)] or (
                    endpoints["protocol"]["prior"] != inputs[str(args.batch / file)]
                ):
                    raise ValueError("Different earlier source pair")
                if any(endpoints["protocol"][k] != params[k] for k in ("model", "runtime", "device", "seed")):
                    raise ValueError("Different single-image conditions")
                native = endpoints["result"]["reads"]
                original_views = {k: native[k] for k in ("original", "swapped", "duplicate")}
                path = args.output / file
                sig = dict(params, weights=weights, source=inputs[str(args.single / file)])
                if not path.exists() and not args.cached:
                    if ctx is None:
                        ctx = context_lines.line_context(params["model"], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Frozen evaluation only")
                    views, info = margin_exchange.conditions(
                        exchange.read_image(root, rows[key]), target,
                        exchange.read_image(root, rows[donor.key]), donor,
                    )
                    if any(old[k] != v for k, v in info.items()):
                        raise ValueError("Different swap geometry")
                    save(path, dict(protocol=sig, result=generate(ctx, views, info, original_views)))
                item = read(path)
                if item["protocol"] != sig:
                    raise ValueError(f"Stale single-image replay at {path}")
                inputs[str(path)] = digest(path)
                extra = item["result"]
                if old["original_masked"] != filtered[key]["masked_input"]:
                    raise ValueError("Different prefilter decision")
                arms = dict(
                    single={**original_views, **extra["extra"]}, api=extra["api"],
                    features=features["result"]["reads"], batch=old["reads"],
                )
                if arms["single"].keys() != arms["batch"].keys():
                    raise ValueError("Missing unbatched controls")
                measured = {}
                for name, reads in arms.items():
                    # The common scorer also expects several extra arms. Only compare the
                    # two endpoints observed under all four implementations.
                    combined = dict(old, reads={**arms["single"], **reads})
                    measured[name] = exchange.measure(combined, labels, links, target, donor)
                differences = metrics.contrast(
                    arms, {name: r["items"] for name, r in measured.items()},
                    dict(original=raw[key], original_filtered=filtered[key]),
                )
                group.append((measured["single"], differences))
            records.append(group)
            print(model, split, i + 1, "of", len(pairs), flush=True)
        for record in metrics.aggregate(records):
            yield dict(model=model, split=split, **record)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main(args):
    if len(args.models) != len(set(args.models)) or (args.limit is not None and args.limit <= 0):
        raise ValueError("Invalid number of samples or repeated models")
    if args.output.resolve() in {d.resolve() for d in (args.reference, args.batch, args.single)}:
        raise ValueError("Use a separate replay directory")
    manifest = args.single / "effects.inputs.json"
    summary = read(manifest)
    if summary["output"] != digest(args.single / "effects.csv"):
        raise ValueError("Stale single-image summary")
    files = (manifest, __file__, metrics.__file__, args.config, support.__file__, exchange.__file__,
             original.__file__)
    inputs = {str(p): digest(p) for p in files}
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    expected, sources = support.scored_sources(args, Path(cfg["bench_root"]), inputs)
    output = args.output / ("pilot.csv" if args.limit else "effects.csv")
    records = (
        r for model in args.models
        for r in evaluate(args, cfg, model, inputs, expected, summary["inputs"], sources)
    )
    print(write_table(records, output), "measurements")
    save(output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    for field in ("source", "alignment", "reference", "batch", "single", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--cached", action="store_true")
    main(parser.parse_args())
