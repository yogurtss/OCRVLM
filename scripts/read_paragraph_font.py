#!/usr/bin/env python3
"""Infer a typeface from the same paragraph and check letters using the agreed face."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_ocr_repair import Paragraph
import read_ocr_repair as app
from run_hncd_config import load_config
from ocr_mech.metrics import paragraph_fonts as rules
from ocr_mech.report.evidence_tables import MODELS


SINGLE = "font_single"
COMBINED = "font_checked"
EXCLUDE = ("georgia.ttf", "calibri.ttf", "consola.ttf")


class FontCheck:
    def __init__(self, directory, tokenizer, limit):
        self.engines = {name: Paragraph(directory/name, tokenizer, limit) for name in rules.FACES}
        self.banks = {name: entry.templates for name, entry in self.engines.items()}

    def review(self, image, source, *, controls=False):
        votes = rules.estimate(image, source, self.banks)
        main = rules.choose(*votes)
        selected = dict(stable=main["stable"])
        detail = dict(main=main)
        if controls:
            selected.update(fixed=rules.REFERENCE, pooled=main["pooled"])
            masked = rules.choose(*votes, omit=EXCLUDE)
            detail["masked"] = masked
            selected["masked"] = masked["stable"]
        answers = {face: self.engines[face].review(image, source)
                   for face in sorted(set(selected.values()))}
        return dict(choices=selected, observations=detail, answers=answers)


def result(check, key):
    return check["answers"][check["choices"][key]]


class FontReader:
    def __init__(self, cfg, model, device, directory, *, single=False):
        self.name = SINGLE if single else COMBINED
        if single:
            self.reader = app.match.prior.FrozenReader(cfg, model, "paragraph", "baseline", device)
        else:
            self.reader = app.CheckedReader(cfg, model, "paragraph", device)
        self.fonts = FontCheck(directory, self.reader.decoder.adapter.tok,
                               cfg["runtime"]["max_new_tokens"]["text"])

    def read(self, path):
        base = self.reader.read(path)
        if self.name == SINGLE and (base["pp6_configured"] or base["pp6_forwards"]):
            raise ValueError("Unexpected auxiliary reader")
        with Image.open(path) as image:
            check = self.fonts.review(image, base["pred"])
        info = result(check, "stable")
        return dict(base, requested=self.name, method=self.name, prior_text=base["pred"],
                    font_check=check["observations"]["main"], shaped=info["shaped"],
                    geometry_edits=info["geometry_edits"], word_edits=info["edits"],
                    word_refused=info["refused"], pred=info["pred"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--fonts", type=Path, required=True, help="Local directory of the seven faces")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--single", action="store_true")
    p.add_argument("images", nargs="+", type=Path)
    args = p.parse_args()
    if any(not path.is_file() for path in [*args.images, *(args.fonts/f for f in rules.FACES)]):
        p.error("Missing font or image")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    reader = FontReader(config, args.model, args.device, args.fonts, single=args.single)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
