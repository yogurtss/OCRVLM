#!/usr/bin/env python3
"""Check paragraphs with real letters and a local font. Work from one native read or checked text."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_shape_check as shape
from run_hncd_config import load_config
from ocr_mech.metrics import letter_templates as rules
from ocr_mech.report.evidence_tables import MODELS


SINGLE = "templates_single"
COMBINED = "templates_checked"


def supplement(old, initial, proposals, tokenizer, limit):
    """Lock existing edits, add disjoint ones and roll back the extra changes together on failure."""
    text = initial["pred"]
    if len(text) != len(old):
        raise ValueError("The first check must preserve length")
    locked = {i for i, (a, b) in enumerate(zip(old, text, strict=True)) if a != b}
    if locked != {e["index"] for e in initial["edits"]}:
        raise ValueError("Unaccounted first-stage edits")
    extra = [e for e in proposals if e["index"] not in locked]
    return shape.match.prior.apply(text, extra, tokenizer, limit)


def review(image, before, initial, tokenizer, limit, templates, *, controls=False):
    """Both the template and the on-page reference are measured before any substitutions."""
    if "�" in before or len(tokenizer.encode(before, add_special_tokens=False)) >= limit:
        options = {k: [] for k in ((rules.PRIMARY, *rules.CONTROLS) if controls else (rules.PRIMARY,))}
    else:
        options = templates.propose(image, before, controls=controls)
    return {k: supplement(before, initial, changes, tokenizer, limit) for k, changes in options.items()}


class TemplateReader:
    def __init__(self, cfg, model, device, font, *, single=False):
        self.templates = rules.Templates(font)
        self.reader = shape.ShapeReader(cfg, model, "paragraph", device, font, single=single)
        self.name = SINGLE if single else COMBINED

    def read(self, path):
        result = self.reader.read(path)
        with Image.open(path) as image:
            tests = review(image, result["prior_text"], result["letters"],
                           self.reader.reader.decoder.adapter.tok, self.reader.limit, self.templates)
        update = tests[rules.PRIMARY]
        return dict(result, requested=self.name, method=self.name, shaped=result["pred"],
                    template_edits=update["edits"], template_refused=update["refused"],
                    pred=update["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--single", action="store_true", help="Generate once and omit the auxiliary OCR")
    cli.add_argument("--font", type=Path, required=True, help="Local font with ASCII letters")
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = TemplateReader(cfg, args.model, args.device, args.font, single=args.single)
    for index, path in enumerate(args.images):
        print(json.dumps(dict(index=index, **reader.read(path)), ensure_ascii=False), flush=True)
