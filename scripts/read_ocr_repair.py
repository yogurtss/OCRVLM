#!/usr/bin/env python3
"""Transcribe a crop with a frozen OCR VLM. In paragraphs check letter changes against the whole word."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_letter_templates as letters
from read_shape_check import CheckedReader, METHODS, ShapeReader, match
from run_hncd_config import load_config
from ocr_mech.metrics import word_fit as rules
from ocr_mech.report.evidence_tables import MODELS


SINGLE = "word_fit_single"
COMBINED = "word_fit_checked"


def decide(image, source, shaped, options, tokenizer, limit, engine, *, controls=False):
    notes = engine.observe(image, source, shaped, options, controls=controls)
    methods = (rules.MAIN, *rules.CONTROLS) if controls else (rules.MAIN,)
    results = {k: match.prior.apply(shaped, rules.select(notes, k), tokenizer, limit) for k in methods}
    return notes, results


class RepairReader:
    def __init__(self, cfg, model, scope, device, font=None, *, single=False):
        if scope not in METHODS:
            raise ValueError("Unknown OCR scope")
        self.name = SINGLE if single else COMBINED
        self.scope, self.single = scope, single
        if scope == "paragraph":
            self.reader = ShapeReader(cfg, model, scope, device, font, single=single)
            self.templates = letters.rules.Templates(font)
            self.engine = rules.WordFit(font)
        elif single:
            self.reader = match.prior.FrozenReader(cfg, model, scope, "baseline", device)
        else:
            self.reader = CheckedReader(cfg, model, scope, device)

    def read(self, path):
        result = self.reader.read(path)
        if self.single and (result["pp6_configured"] or result["pp6_forwards"]):
            raise ValueError("Unexpected auxiliary reader")
        if self.scope != "paragraph":
            return dict(result, requested=self.name)
        tokenizer = self.reader.reader.decoder.adapter.tok
        limit = self.reader.limit
        source, shaped = result["prior_text"], result["pred"]
        with Image.open(path) as image:
            options = letters.review(image, source, result["letters"], tokenizer, limit,
                                     self.templates, controls=True)
            notes, decisions = decide(image, source, shaped, options, tokenizer, limit, self.engine)
        selected = decisions[rules.MAIN]
        return dict(result, requested=self.name, method=self.name, shaped=shaped,
                    templated=options["templates"]["pred"], word_proposals=notes,
                    word_edits=selected["edits"], word_refused=selected["refused"], pred=selected["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--scope", choices=METHODS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--single", action="store_true", help="Generate once without auxiliary OCR")
    cli.add_argument("--font", type=Path, help="A local font with ASCII letters is needed for paragraphs")
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.scope == "paragraph" and not (args.font and args.font.is_file()):
        cli.error("Paragraphs require --font pointing to an installed font")
    for path in args.images:
        if not path.is_file():
            cli.error(f"Missing input at {path}")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = RepairReader(cfg, args.model, args.scope, args.device, args.font, single=args.single)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
