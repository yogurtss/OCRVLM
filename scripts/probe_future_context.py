#!/usr/bin/env python3
"""Read identical target crops with conflicting visual continuations, with cache exchanges."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.data import future_context as design
from ocr_mech.tracing import future_context, stop_routes, stop_probe
from ocr_mech.interventions import word_check


def signature(cfg, model, device):
    return dict(
        implementation=[
            digest(m.__file__)
            for m in (design, future_context, stop_routes, stop_probe, word_check)
        ],
        model=cfg["models"][model],
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        device=device,
        lock=digest(design.LOCK),
    )


def record(path, spec):
    item = read(path)
    if spec != item["protocol"]:
        raise ValueError(f"Stale word contrast in {path}")
    return item["item"]


def run(cfg, args, model, lock, fonts):
    base = signature(cfg, model, args.device)
    ctx = None
    for case in design.items():
        if case.language not in args.languages or (args.limit and case.number >= args.limit):
            continue
        path = args.output / model / (case.key + ".json")
        spec = dict(base, id=case.key)
        if path.exists():
            record(path, spec)
            continue
        images, geometry = design.render(case, fonts[case.language])
        design.validate(images, geometry)
        if (
            dict(sha256=design.fingerprint(images), group=case.group, **geometry)
            != lock["pairs"][case.key]
        ):
            raise ValueError("Rendering differs from the reference")
        if ctx is None:
            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
            if any(p.requires_grad for p in ctx.model.parameters()):
                raise ValueError("Require frozen inference")
        output = future_context.evaluate(ctx, case, images, geometry)
        save(path, dict(protocol=spec, item=output))
        if case.number % 4 == 0:
            print(model, case.key, flush=True)
    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--english", default="DejaVuSerif.ttf")
    p.add_argument("--chinese", default="simsun.ttc")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--languages", nargs="+", choices=["en", "zh"], default=["en", "zh"])
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    lock = read(design.LOCK)
    fonts = design.fonts(args.english, args.chinese)
    if lock["source"] != digest(design.SOURCE) or lock["fonts"] != {
        k: digest(v.path) for k, v in fonts.items()
    }:
        raise ValueError("Unexpected inputs")
    for m in args.models:
        run(cfg, args, m, lock, fonts)


if __name__ == "__main__":
    main()
