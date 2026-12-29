#!/usr/bin/env python3
"""Save region OCR traces without labels, then optionally run paired explanatory probes."""

from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from pathlib import Path

from PIL import Image
import torch
from run_hncd_config import load_config

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC, REVISION
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments import word_regions
from ocr_mech.interventions import word_views, word_check

LOCK = Path(__file__).resolve().parents[1] / "configs/datasets/word_regions.lock.json"


def load_samples(bench, suite):
    path = bench / "word_regions" / (suite + ".jsonl")
    expected = read(LOCK)["sets"][suite]
    if digest(path) != expected["digest"]:
        raise ValueError("Changed word data")
    rows = read_rows(path)
    if len(rows) != expected["n"] or len(set(r["sample_id"] for r in rows)) != len(rows):
        raise ValueError("Incomplete word set")
    return rows


def load_image(bench, row):
    with Image.open(bench / row["image"]) as im:
        image = im.convert("RGB")
    if sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]:
        raise ValueError("Different source word")
    return image


def reference(root, row, model, stage):
    return root / model / stage / (row["sample_id"] + ".json")


def compare(path, protocol):
    item = read(path)
    if item["protocol"] != protocol:
        raise ValueError(f"Stale word-region output {path}")
    return item["item"]


def signature(cfg, model, stage, device):
    return dict(
        model=cfg["models"][model] if model != "pp6" else REVISION,
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        device=device,
        stage=stage,
        implementation=[digest(m.__file__) for m in (word_regions, word_views, word_check)],
        driver=digest(__file__),
        lock=digest(LOCK),
    )


def protocol(root, row, model, stage, base):
    record = dict(base, id=row["sample_id"], pixel=row["pixel_sha256"])
    if stage == "read" and model != "pp6":
        record["auxiliary"] = digest(reference(root, row, "pp6", "read"))
    if stage == "explain":
        record["read"] = digest(reference(root, row, model, "read"))
    return record


@torch.inference_mode()
def run(cfg, args, model):
    bench = Path(cfg["bench_root"])
    ctx = None
    for suite in args.suites:
        rows = load_samples(bench, suite)
        root = args.output / suite
        stages = ["read"] if model == "pp6" else args.stages
        for stage in stages:
            if suite == "ordinary" and stage == "explain":
                continue
            base = signature(cfg, model, stage, args.device)
            for i, row in enumerate(rows):
                path = reference(root, row, model, stage)
                spec = protocol(root, row, model, stage, base)
                if path.exists():
                    compare(path, spec)
                else:
                    if ctx is None:
                        if model == "pp6":
                            ctx = LineCTC(
                                cfg["optional_methods"]["evidence_lines"]["root"], args.device
                            )
                        else:
                            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Frozen inference only")
                    image = load_image(bench, row)
                    if model == "pp6":
                        views, _ = word_views.word_views(image)
                        item = word_regions.read_ctc(ctx, image, views)
                    elif stage == "read":
                        aux = reference(root, row, "pp6", stage)
                        auxspec = protocol(
                            root, row, "pp6", stage, signature(cfg, "pp6", stage, args.device)
                        )
                        item = word_regions.recognize(ctx, image, compare(aux, auxspec))
                    else:
                        item = word_regions.label_pair(ctx, image, row)
                    save(path, dict(protocol=spec, item=item))
                if i % 20 == 0 or i + 1 == len(rows):
                    print(model, suite, stage, i + 1, "of", len(rows), flush=True)
    del ctx
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--suites", nargs="+", choices=list(read(LOCK)["sets"]), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["pp6", "paddle18", "paddle16", "ovis"])
    p.add_argument("--stages", nargs="+", choices=["read", "explain"], default=["read", "explain"])
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    for model in args.models:
        run(cfg, args, model)


if __name__ == "__main__":
    main()
