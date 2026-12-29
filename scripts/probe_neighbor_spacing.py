#!/usr/bin/env python3
"""Measure frozen-reader evidence for a letter independently of its neighbors' positions."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import gc
from hashlib import sha256
from math import isfinite
from pathlib import Path

from PIL import Image, ImageFont
import torch
from transformers import AutoTokenizer

import probe_printed_pairs as printed
import probe_spelling_history as history
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import neighbor_spacing as metrics
from ocr_mech.report.evidence_tables import MODELS, write_table


def plan(tok, sample):
    record = sample["record"]
    source, tail = "\n".join(record["lines"]).split("{}")
    variants = dict(X=record["altered"], O=record["normal"])
    design = history.decision(tok, source, variants, tail)
    if not design["stable"] or not design["prefix_match"]:
        raise ValueError(f"Unstable token boundary for {sample['id']}")
    return design


def frames(args, samples):
    fonts = {}
    for sample in samples:
        key = (sample["face"], sample["render"])
        if key not in fonts:
            size = metrics.printout.RENDER[key[1]][0]*metrics.printout.SCALE
            fonts[key] = ImageFont.truetype(str(args.fonts/key[0]), size)
        views, design = metrics.layout(sample["record"], fonts[key], key[1])
        if sample["box"] != design["box"]:
            raise ValueError("Different word box")
        for k, tag in zip(metrics.KEYS, metrics.printout.FORMS, strict=True):
            with Image.open(sample["paths"][tag]) as image:
                if image.size != views[k].size or image.convert("RGB").tobytes() != views[k].tobytes():
                    raise ValueError("Different original image")
        pixels = {k: sha256(v.tobytes()).hexdigest() for k, v in views.items()}
        yield sample, views, dict(**design, pixels=pixels, size=list(views["O"].size))


@torch.inference_mode()
def measure(net, views, design):
    x, o = (design["suffix"][k][0] for k in ("X", "O"))
    if x == o:
        raise ValueError("Identical first decision")
    results = {}
    for k, img in views.items():
        h = design["pixels"][k]
        if h in results:
            continue
        data = net.prepare([img], "text")
        scores = history.trace.logits(net, net.visual(data), design["common"])
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid logits")
        results[h] = dict(x=float(scores[x]), o=float(scores[o]), grid=data["image_grid_thw"][0].tolist())
    return results


def verify(results, design):
    if set(results) != set(design["pixels"].values()) or len({tuple(r["grid"]) for r in results.values()}) != 1:
        raise ValueError("Missing contrasts or grid drift")
    scores = {k: results[h]["x"]-results[h]["o"] for k, h in design["pixels"].items()}
    out = metrics.effects(scores, design["widths"])
    if not all(map(isfinite, scores.values())) or abs(out["joint"]-out["glyph"]-out["spacing"]) > 1e-7:
        raise ValueError("Invalid decomposition")
    if out["gap_scale"] == 0 and any(out[k] != 0 for k in ("spacing", "empty", "interaction")):
        raise ValueError("Nonzero control with identical widths")
    return out


def per_model(args, cfg, model, samples, inputs):
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    layouts = {s["page"]: plan(tok, s) for s in samples[:20]}
    root = args.output/model
    net = None
    counts = Counter()
    if not args.plan:
        sources = [metrics, metrics.printout, history, history.trace, history.spelling_history, printed]
        version = dict(reader=history.direct.protocol(cfg, model, args.device), driver=digest(__file__),
                       threads=torch.get_num_threads(), sources=[digest(m.__file__) for m in sources])
        settings = root/"settings.json"
        if not settings.exists() and not args.cached:
            save(settings, version)
        if read(settings) != version:
            raise ValueError("Changed protocol or weights")
        inputs[str(settings)] = digest(settings)
    for i, (s, views, image) in enumerate(frames(args, samples), 1):
        design = dict(**layouts[s["page"]], **image)
        counts[len(set(image["pixels"].values()))] += 1
        if args.plan:
            continue
        path = root/(s["id"]+".json")
        identity = dict(settings=inputs[str(settings)], page=s["id"], design=design)
        if not args.cached and not path.exists():
            if net is None:
                net = line_context(cfg["models"][model], cfg["runtime"], args.device)
                if net.model.training or any(p.requires_grad for p in net.model.parameters()):
                    raise ValueError("Model should be frozen")
            if plan(net.tok, s) != layouts[s["page"]]:
                raise ValueError("Different tokenizer")
        values = memo(path, identity, lambda: measure(net, views, design), args, inputs)
        yield dict(model=model, id=s["id"], face=s["face"], render=s["render"], page=s["page"],
                   wide=metrics.large(s["record"]), unique=len(values), **verify(values, design))
        if i % 10 == 0:
            print(model, i, "of", len(samples), flush=True)
    print(model, "layouts", dict(counts), "forwards", sum(k*v for k, v in counts.items()), flush=True)


def run(args):
    cfg = load_config(args.config)
    inputs = {str(p): digest(p) for p in (args.config, __file__, metrics.__file__)}
    torch.manual_seed(cfg["seed"])
    samples = printed.roster(Namespace(output=args.printed, cached=True, fonts=args.fonts), inputs)
    trials, rows = [], []
    for model in MODELS:
        observations = list(per_model(args, cfg, model, samples, inputs))
        if not args.plan:
            trials.extend(observations)
            rows.extend(metrics.summarize(model, observations, cfg["seed"]))
        gc.collect()
        if args.device.startswith("cuda") and not args.cached and not args.plan:
            torch.cuda.empty_cache()
    if not args.plan:
        outputs = {}
        for name, records in dict(trials=trials, effects=metrics.adjust(rows, MODELS)).items():
            dest = args.output/(name+".csv")
            print(write_table(records, dest), dest)
            outputs[name] = digest(dest)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--printed", type=Path, default=Path("runs/evidence/printed-pairs"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/neighbor-spacing"))
    p.add_argument("--device", default="cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(p.parse_args())
