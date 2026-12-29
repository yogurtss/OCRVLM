#!/usr/bin/env python3
"""Factorial test of fixed-position visual spacing and alternative token paths."""

import argparse
import csv
import gc
from pathlib import Path

import torch

from probe_word_regions import load_image, load_samples, compare, LOCK
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, save
from ocr_mech.data import word_spacing as design
from ocr_mech.interventions import word_check
from ocr_mech.metrics.word_spacing import aggregate
from ocr_mech.tracing import word_spacing


def run(cfg, args, model, inputs):
    base = dict(
        model=cfg["models"][model],
        runtime=cfg["runtime"],
        device=args.device,
        seed=cfg["seed"],
        lock=digest(LOCK),
        code=[digest(k.__file__) for k in (word_check, word_spacing, design)],
    )
    bench = Path(cfg["bench_root"])
    ctx = None
    out = []
    for suite in args.suites:
        rows = load_samples(bench, suite)
        records = []
        for i, (key, a, b) in enumerate(design.examples(rows)):
            images, info = design.render(a["gt"], b["gt"])
            for name, r in (("changed", a), ("regular", b)):
                source = load_image(bench, r)
                x = 0 if info["left"] else info["gap"]
                view = images[name, "outer"].crop((x, 0, x + source.width, source.height))
                if source.tobytes() != view.tobytes():
                    raise ValueError("Word contains changes beyond spacing")
            path = args.output / suite / model / (key + ".json")
            spec = dict(base, pair=key, details=info)
            if not path.exists() and not args.cached:
                if ctx is None:
                    ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                    if any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Expected frozen parameters")
                item = word_spacing.probe(ctx, a["gt"], b["gt"], images, info)
                save(path, dict(protocol=spec, item=item))
            entry = compare(path, spec)
            inputs[str(path)] = digest(path)
            records.append((a["group_id"], a["gt"], b["gt"], entry))
            if i % 10 == 0:
                print(model, suite, i + 1, "of", len(rows) // 2, flush=True)
        out.extend(dict(model=model, suite=suite, **v) for v in aggregate(records))
    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument(
        "--suites",
        nargs="+",
        default=["matched_development", "matched_repeat"],
        choices=["matched_development", "matched_repeat"],
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    rows, inputs = [], {}
    for m in args.models:
        rows.extend(run(cfg, args, m, inputs))
    with (args.output / "effects.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(args.output / "inputs.json", inputs)
    print(len(rows), "comparisons")


if __name__ == "__main__":
    main()
