#!/usr/bin/env python3
"""Move boundaries in a two-by-two design on new rendered word pairs."""

import argparse
import gc
from pathlib import Path

from PIL import ImageFont
import torch

from probe_word_controls import LOCK as SIBLINGS, PREVIOUS, manifest
from probe_word_regions import compare
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, save
from ocr_mech.data import word_cuts as design
from ocr_mech.interventions import word_check
from ocr_mech.metrics import word_cuts as metrics
from ocr_mech.report.evidence_tables import write_table
from ocr_mech.tracing import word_cuts


def experiment(args, cfg):
    font = ImageFont.truetype(design.FONT, 20)
    inputs = {"metrics": digest(metrics.__file__)}
    protocol = dict(
        locks=[digest(p) for p in (SIBLINGS, PREVIOUS)],
        font=digest(font.path),
        device=args.device,
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        code=[digest(k.__file__) for k in (design, word_check, word_cuts)],
    )
    for model in args.models:
        ctx = None
        for suite in ("regression", "siblings"):
            records = []
            for r in manifest(Path(cfg["bench_root"]), suite):
                words = [r["alternative"], r["gt"]]
                if design.letter_index(*words) is None:
                    continue
                images, details = design.render_pair(*words)
                path = args.output / suite / model / (r["sample_id"] + ".json")
                sig = dict(protocol, id=r["sample_id"], model=cfg["models"][model], details=details)
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected frozen model")
                    item = word_cuts.measure(ctx, images, words, details["cuts"])
                    save(path, dict(protocol=sig, item=item))
                value = compare(path, sig)
                inputs[str(path)] = digest(path)
                records.append((r["group_id"], value, words, details["cuts"]))
                if len(records) % 20 == 1:
                    print(model, suite, len(records), flush=True)
            if len(records) != {"regression": 88, "siblings": 93}[suite]:
                raise ValueError("Incomplete new matched pairs")
            yield from (dict(model=model, suite=suite, **v) for v in metrics.aggregate(records))
        del ctx
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    save(args.output / "inputs.json", inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    print(write_table(experiment(args, cfg), args.output / "effects.csv"), "effects")
