#!/usr/bin/env python3
"""Collect a new word and font panel using the frozen reader and the six earlier layouts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import ImageFont
import torch

import probe_print_transfer as archive
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import print_transfer as study
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/print_extra.json")
PIN = "c628bdf2088e8d6e82f2fad3ad7c2a7e798f6eda8ecced05c5aab03cfab8e962"


def prepare(args, inputs):
    if digest(LOCK) != PIN:
        raise ValueError("Changed extra print cases")
    spec = read(LOCK)
    inputs[str(LOCK)] = PIN
    seen = Counter()
    samples = []
    for face, sha in spec["fonts"].items():
        path = args.fonts/face
        if digest(path) != sha:
            raise ValueError("Changed evaluation font")
        inputs[str(path)] = sha
        font = ImageFont.truetype(str(path), study.POINTS*study.pair.SCALE)
        for i, r in enumerate(spec["records"]):
            change, = [a+b for a, b in zip(r["normal"], r["altered"], strict=True) if a != b]
            seen[face, change] += 1
            pages, pitch, spans = study.render(r, font)
            labels = {k: {} for k in study.FORMS}
            for (k, m), image in pages.items():
                p = archive.keep(image, args.output/"images", not args.plan)
                inputs[str(p)] = digest(p)
                labels[k][m] = str(p)
            samples.append(dict(page=i, face=face, record=r, pitch=pitch, spans=spans, paths=labels))
    paths = {p for s in samples for g in s["paths"].values() for p in g.values()}
    if (len(samples) != 48 or len(paths) != 576 or len(seen) != 24 or set(seen.values()) != {2}
            or any((f, x[::-1]) not in seen for f, x in seen)):
        raise ValueError("Missing or duplicated word, image or transfer")
    manifest = args.output/"design.json"
    if args.plan and not manifest.exists():
        save(manifest, samples)
    if read(manifest) != samples:
        raise ValueError("Changed page layout")
    inputs[str(manifest)] = digest(manifest)
    return samples


def run(args):
    inputs = {str(p): digest(p) for p in (__file__, archive.__file__)}
    design = prepare(args, inputs)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.plan:
        for model in MODELS:
            signature = archive.bench.bench.direct.protocol(cfg, model, args.device)
            print(model, len(design), archive.bench.bench.direct.fingerprint(signature))
        return
    if args.model:
        if args.device.startswith("cuda"):
            torch.cuda.set_device(args.device)
        archive.record(args, cfg, design, inputs, args.model)
        return
    results = [archive.record(args, cfg, design, inputs, m) for m in MODELS]
    outputs = {}
    for i, key in enumerate(("scores", "swaps", "tests")):
        rows = [r for triplet in results for r in triplet[i]]
        if key == "tests":
            rows = list(archive.adjusted(rows, 36))
        path = args.output/(key+".csv")
        print(write_table(rows, path), path)
        outputs[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--fonts", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/print-extra"))
    cli.add_argument("--device", default="cuda:0")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--model", choices=MODELS)
    mode.add_argument("--cached", action="store_true")
    run(cli.parse_args())
