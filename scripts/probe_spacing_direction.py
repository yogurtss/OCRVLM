#!/usr/bin/env python3
"""Distinguish a general preference for rare spellings after spacing from a width-specific cue."""

from argparse import ArgumentParser
from collections import Counter
import gc
from hashlib import sha256
from pathlib import Path

from PIL import ImageFont
import torch
from transformers import AutoTokenizer

import probe_neighbor_spacing as prior
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import spacing_direction as rules
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/spacing_direction.json")
PIN = "e2a0d5fa239d9b432a439f332fd19b8fb0d4a7ee226b41ba7cbcf9bb84557ccb"
TRACE = prior.history.trace


def design(args):
    fonts = [args.font, args.second]
    if digest(LOCK) != PIN:
        raise ValueError("Different word assignment")
    cfg = read(LOCK)
    if len(fonts) != len(cfg["fonts"]) or {p.name: digest(p) for p in fonts} != cfg["fonts"]:
        raise ValueError("Mismatched fonts")
    rows = cfg["records"]
    patterns = Counter()
    for r in rows:
        rules.direction(r)
        _, keys, _ = rules.base.changed(r)
        patterns[keys["O"]+keys["X"]] += 1
    if patterns != {k: 8 for k in ("mn", "nm", "vw", "wv")} or len({
            r[k] for r in rows for k in rules.base.printout.FORMS}) != 64:
        raise ValueError("Expected 32 unique matched pairs")
    return rows, fonts


def frames(rows, fonts):
    layout = rules.base.printout
    em = layout.RENDER[rules.RENDER][0]*layout.SCALE
    for face in fonts:
        font = ImageFont.truetype(str(face), em)
        for i, row in enumerate(rows):
            compressed, original = rules.base.layout(row, font, rules.RENDER)
            wide = original["widths"]
            if rules.direction(row)*(wide["X"]-wide["O"]) <= 0:
                raise ValueError("Expected two different widths")
            tiles, controls = rules.tile_views(row, font)
            views = {k: v for k, v in compressed.items() if len(k) == 3 and not k.startswith("_")}
            if len(views) != 8:
                raise ValueError("Incomplete compressed contrasts")
            views.update(tiles)
            pixels = {k: sha256(v.tobytes()).hexdigest() for k, v in views.items()}
            sizes = {k: list(v.size) for k, v in views.items()}
            yield i, face.name, views, dict(compressed=original, natural=controls, pixels=pixels, sizes=sizes)


@torch.inference_mode()
def measure(net, image, info, generate):
    data = net.prepare([image], "text")
    visual = net.visual(data)
    stats = TRACE.margins(net, visual, info)
    logits = TRACE.logits(net, visual, info["common"])
    masses = logits.log_softmax(-1)
    x, o = [info["suffix"][k][0] for k in ("X", "O")]
    if abs(float(logits[x]-logits[o])-stats["first"]) > 1e-5 or not torch.isfinite(masses).all():
        raise ValueError("Disagreement on the original query")
    greedy = TRACE.greedy(net, visual, info) if generate else None
    return dict(**stats, x_mass=float(masses[x]), o_mass=float(masses[o]),
                grid=data["image_grid_thw"][0].tolist(), greedy=greedy)


def score(row, identity, values):
    pixels = identity["design"]["pixels"]
    if set(values) != set(pixels.values()):
        raise ValueError("Missing or duplicated image observations")
    matched = {k: values[p] for k, p in pixels.items()}
    for group in (True, False):
        if len({tuple(v["grid"]) for k, v in matched.items() if ("_" in k) == group}) != 1:
            raise ValueError("Different grid inside a comparison")
    s = rules.direction(row)
    result = rules.contrast(matched, s)
    outcomes = {}
    for arm in rules.TILES:
        for g in ("O", "X"):
            k = arm+"_"+g
            word = matched[k]["greedy"]["word"]
            outcomes[k] = ("O" if word == row["normal"] else "X" if word == row["altered"]
                           else "other" if word else "missing")
    return dict(direction=s, suffix_lengths_equal=len(identity["query"]["suffix"]["O"]) ==
                len(identity["query"]["suffix"]["X"]), effects=result, choices=outcomes,
                drift=max(r["causal_drift"] for r in matched.values()))


def per_model(args, cfg, rows, fonts, inputs, m):
    tok = AutoTokenizer.from_pretrained(cfg["models"][m]["path"], local_files_only=True)
    plans = [prior.plan(tok, dict(record=r, id=str(i))) for i, r in enumerate(rows)]
    version = dict(reader=prior.history.direct.protocol(cfg, m, args.device), driver=digest(__file__),
                   threads=torch.get_num_threads(), pin=PIN,
                   sources=[digest(x.__file__) for x in (prior, prior.history, TRACE, rules, rules.base,
                                                          rules.base.printout)])
    folder = args.output/m
    settings = folder/"settings.json"
    if not args.plan:
        if not settings.exists() and not args.cached:
            save(settings, version)
        if read(settings) != version:
            raise ValueError("Different model setup")
        inputs[str(settings)] = digest(settings)
    net = None
    n = 0
    for step, (i, f, images, meta) in enumerate(frames(rows, fonts), 1):
        n += len(set(meta["pixels"].values()))
        if args.plan:
            continue
        path = folder/f"{i:02d}-{f}.json"
        identity = dict(settings=inputs[str(settings)], page=i, face=f, design=meta, query=plans[i])
        if not args.cached and not path.exists():
            if net is None:
                net = line_context(cfg["models"][m], cfg["runtime"], args.device)
                if net.model.training or any(p.requires_grad for p in net.model.parameters()):
                    raise ValueError("The model must be frozen")
            if prior.plan(net.tok, dict(record=rows[i], id=str(i))) != plans[i]:
                raise ValueError("Tokenization changed")

        def infer():
            values = {}
            for k, image in images.items():
                key = meta["pixels"][k]
                if key not in values:
                    values[key] = measure(net, image, plans[i], "_" in k)
            return values

        values = memo(path, identity, infer, args, inputs)
        yield dict(model=m, page=i, face=f, **score(rows[i], identity, values))
        if step % 4 == 0:
            print(m, step, "of 64", flush=True)
    print(m, "images", n, "stable boundaries", len(plans), flush=True)


def run(args):
    cfg = load_config(args.config)
    rows, fonts = design(args)
    torch.manual_seed(cfg["seed"])
    inputs = {str(p): digest(p) for p in (args.config, __file__, rules.__file__, LOCK, *fonts)}
    trials, effects = [], []
    for m in MODELS:
        batch = list(per_model(args, cfg, rows, fonts, inputs, m))
        if args.plan:
            continue
        for row in batch:
            trials.append({k: v for k, v in row.items() if k not in ("effects", "choices")}
                          | row["effects"] | row["choices"])
        for r in rules.aggregate(batch, [p.name for p in fonts], cfg["seed"]):
            effects.append(dict(model=m, **r))
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
    if not args.plan:
        outputs = {}
        for key, data in dict(trials=trials, effects=rules.adjusted(effects, MODELS)).items():
            target = args.output/(key+".csv")
            print(write_table(data, target), target)
            outputs[key] = digest(target)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--second", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/spacing-direction"))
    cli.add_argument("--device", default="cpu")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(cli.parse_args())
