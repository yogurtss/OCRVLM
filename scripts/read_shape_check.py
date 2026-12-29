#!/usr/bin/env python3
"""Transcribe a crop. In paragraphs, recheck letters against other words of compatible shape."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from read_checked import CheckedReader, METHODS
import read_matched_letters as match
from run_hncd_config import load_config
from ocr_mech.metrics import letter_geometry as geometry
from ocr_mech.report.evidence_tables import MODELS


COMBINED = "shape_checked"
SINGLE = "shape_single"


def supported(bank, offers):
    return [e for e in offers if match.keep(e, match.PRIMARY) and
            geometry.compare(bank, e["old"], e["new"])["shape"]]


def check(image, text, tokenizer, limit, advances, bank):
    """No page ID, task labels, scores from other images, or candidate spellings."""
    info = match.examine(image, text, tokenizer, limit, advances)
    edits = supported(bank, info["offers"])
    outcome = match.prior.apply(text, edits, tokenizer, limit)
    return dict(before=text, sites=info["sites"], offered=len(info["offers"]),
                matched=info["results"][match.PRIMARY]["pred"], **outcome)


class ShapeReader:
    def __init__(self, cfg, model, scope, device, font=None, *, single=False):
        self.scope = scope
        self.single = single
        if scope == "paragraph":
            if not font:
                raise ValueError("A local font is needed to estimate letter dimensions")
            self.bank = geometry.alphabet(font)
            self.advance = match.glyphs.Advances(font)
            self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if single:
            if scope != "paragraph":
                raise ValueError("The single model spelling check expects a paragraph")
            self.reader = match.prior.FrozenReader(cfg, model, scope, "baseline", device)
        else:
            self.reader = CheckedReader(cfg, model, scope, device)

    def read(self, path):
        result = self.reader.read(path)
        if self.scope != "paragraph":
            return dict(result, requested=COMBINED, prior_text=result["pred"])
        if self.single and (result["pp6_configured"] or result["pp6_forwards"]):
            raise ValueError("Unexpected auxiliary reader")
        with Image.open(path) as im:
            patch = check(im, result["pred"], self.reader.decoder.adapter.tok, self.limit,
                          self.advance, self.bank)
        name = SINGLE if self.single else COMBINED
        return dict(result, requested=name, method=name, prior_text=result["pred"],
                    pred=patch["pred"], letters=patch)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--scope", choices=METHODS, default="paragraph")
    cli.add_argument("--single", action="store_true", help="Paragraphs only, omit the auxiliary OCR")
    cli.add_argument("--font", type=Path, help="For paragraphs provide a local font with ASCII letters")
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.scope == "paragraph" and not (args.font and args.font.is_file()):
        cli.error("--font must point to a local font for paragraphs")
    if args.single and args.scope != "paragraph":
        cli.error("--single only applies to paragraphs")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = ShapeReader(cfg, args.model, args.scope, args.device, args.font, single=args.single)
    for index, path in enumerate(args.images):
        print(json.dumps(dict(index=index, **reader.read(path)), ensure_ascii=False), flush=True)
