#!/usr/bin/env python3
"""Change channel orientation within and outside two printed words on the same frozen VLM."""

from argparse import ArgumentParser
import gc
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_spelling_history as history
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import channel_effects as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table


def decisions(tok, sample, carrier):
    design = history.plan(tok, sample, carrier)
    return dict(first=design["first"], second={k: design["later"][k] for k in metrics.HISTORIES})


@torch.inference_mode()
def measure(ctx, rgb, layout):
    data = ctx.prepare([Image.fromarray(rgb)], "text")
    features = ctx.visual(data)

    def diff(prefix):
        scores = history.trace.logits(ctx, features, prefix["common"])
        x, o = (prefix["suffix"][k][0] for k in ("X", "O"))
        if x == o:
            raise ValueError("The decision tokens should differ")
        return float(scores[x]-scores[o])

    return dict(first=diff(layout["first"]), second={k: diff(p) for k, p in layout["second"].items()},
                grid=data["image_grid_thw"][0].tolist())


def per_model(args, cfg, model, frames, inputs):
    root = args.output/model
    version = dict(reader=history.direct.protocol(cfg, model, args.device), driver=digest(__file__),
                   sources=[digest(p.__file__) for p in (metrics, metrics.ink_channels, history, history.trace,
                                                          history.repeated, history.spelling_history,
                                                          history.repeated_spelling)])
    settings = root/"settings.json"
    if not args.plan:
        if not settings.exists() and not args.cached:
            save(settings, version)
        if read(settings) != version:
            raise ValueError("Changed protocol or weights")
        inputs[str(settings)] = digest(settings)
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    records = []
    net = None
    ready = 0
    for idx, (sample, carrier) in enumerate(frames):
        if carrier is None:
            continue
        ready += 1
        design = decisions(tok, sample, carrier)
        if args.plan:
            continue
        checked = False
        results = {}
        for case, path in sample["paths"].items():
            if digest(path) != inputs[str(path)]:
                raise ValueError("Altered spelling image")
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            results[case] = {}
            for view, pixels in metrics.prepare(rgb, sample["positions"], sample["size"]):
                target = root/f"{idx:02d}-{case}-{view}.json"
                identity = dict(page=sample["key"], case=case, view=view, image=inputs[str(path)],
                                pixels=sha256(pixels.tobytes()).hexdigest(), settings=inputs[str(settings)],
                                layout=history.direct.fingerprint(design))
                if not args.cached and not target.exists():
                    if net is None:
                        net = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if net.model.training or any(p.requires_grad for p in net.model.parameters()):
                            raise ValueError("Model should be frozen")
                    if not checked and decisions(net.tok, sample, carrier) != design:
                        raise ValueError("Different tokenizer")
                    checked = True
                results[case][view] = memo(target, identity, lambda: measure(net, pixels, design),
                                           args, inputs)
        records.append(results)
        print(model, idx+1, "of", len(frames), flush=True)
    print(model, "aligned", ready, "of", len(frames), flush=True)
    return [] if args.plan else list(metrics.summarize(model, records, cfg["seed"]))


def run(args):
    cfg = load_config(args.config)
    inputs = {str(p): digest(p) for p in (args.config, __file__, metrics.__file__)}
    torch.manual_seed(cfg["seed"])
    samples = history.repeated.roster(Path(cfg["bench_root"]), args.repeated, True, inputs)
    design = args.repeated/"design.json"
    inputs[str(design)] = digest(design)
    frames = list(history.carriers(args.repeated, samples, inputs))
    rows = []
    for model in MODELS:
        rows.extend(per_model(args, cfg, model, frames, inputs))
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        dest = args.output/"effects.csv"
        print(write_table(metrics.adjust(rows, MODELS), dest), dest)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=dict(effects=digest(dest))))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/channel-effects"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--cached", action="store_true")
    run(parser.parse_args())
