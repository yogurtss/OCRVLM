#!/usr/bin/env python3
"""Supplement the fixed reader with font-dependent edits while protecting repeated original letters."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_paragraph_font as fonts
from run_hncd_config import load_config
from ocr_mech.metrics import letter_veto as rules
from ocr_mech.report.evidence_tables import MODELS


SINGLE = "verified_single"
COMBINED = "verified_checked"


def verify(image, source, observations, engines, tok, limit, *, controls=False):
    methods = rules.METHODS if controls else (rules.MAIN,)
    available = observations["answers"]
    fixed = available[fonts.rules.REFERENCE]
    if fixed["source"] != source:
        raise ValueError("Wrong starting point")
    notes, results = {}, {}
    for method in methods:
        policy = method if method in ("pooled", "masked") else "stable"
        face = observations["choices"][policy]
        if face not in notes:
            changes = rules.additions(source, fixed, available[face])
            notes[face] = rules.observe(image, source, changes, engines[face])
        changes = [e for e in notes[face] if rules.accept(e, method)]
        out = fonts.app.match.prior.apply(fixed["pred"], changes, tok, limit)
        results[method] = dict(out, face=face)
    return dict(before=fixed["pred"], source=source, notes=notes, results=results)


class VerifiedReader:
    def __init__(self, cfg, model, scope, device, directory=None, *, single=False):
        self.name = SINGLE if single else COMBINED
        self.scope = scope
        if scope == "paragraph":
            reader = fonts.FontReader(cfg, model, device, directory, single=single)
            self.reader, self.check = reader.reader, reader.fonts
            self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        else:
            self.reader = fonts.app.RepairReader(cfg, model, scope, device, single=single)

    def read(self, path):
        original = self.reader.read(path)
        if self.name == SINGLE and (original["pp6_configured"] or original["pp6_forwards"]):
            raise ValueError("Unexpected auxiliary OCR")
        if self.scope != "paragraph":
            return dict(original, requested=self.name)
        text = original["pred"]
        with Image.open(path) as im:
            info = self.check.review(im, text)
            ref = fonts.rules.REFERENCE
            if ref not in info["answers"]:
                info["answers"][ref] = self.check.engines[ref].review(im, text)
            log = verify(im, text, info, self.check.engines, self.reader.decoder.adapter.tok, self.limit)
        fixed = info["answers"][ref]
        final = log["results"][rules.MAIN]
        return dict(original, requested=self.name, method=self.name, prior_text=text,
                    font_check=info["observations"]["main"], shaped=fixed["shaped"],
                    geometry_edits=fixed["geometry_edits"], word_edits=fixed["edits"],
                    fixed=log["before"], font_proposals=log["notes"][final["face"]],
                    font_edits=final["edits"], font_refused=final["refused"], pred=final["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--scope", choices=fonts.app.METHODS, required=True)
    cli.add_argument("--fonts", type=Path)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--single", action="store_true")
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.scope == "paragraph" and (not args.fonts or any(
        not (args.fonts/f).is_file() for f in fonts.rules.FACES
    )):
        cli.error("For paragraphs, --fonts must contain the seven specified faces")
    if any(not p.is_file() for p in args.images):
        cli.error("Missing image")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    reader = VerifiedReader(config, args.model, args.scope, args.device, args.fonts, single=args.single)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
