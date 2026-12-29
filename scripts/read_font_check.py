#!/usr/bin/env python3
"""Keep or withdraw individual visual edits using alternative renderings of each word."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_print_support as support
from run_hncd_config import load_config
from ocr_mech.metrics import font_check as rules
from ocr_mech.report.evidence_tables import MODELS


def inspect(image, source, previous, edits, library, tokenizer, limit, *, controls=False):
    notes = library.measure(image, source, previous, edits)
    methods = rules.METHODS if controls else (rules.MAIN,)
    return notes, {m: support.apply(source, rules.select(source, previous, notes, m), tokenizer, limit)
                   for m in methods}


class FontReader:
    def __init__(self, cfg, model, device, fonts, *, single=False):
        self.library = rules.Library(fonts)
        self.reader = support.SupportReader(cfg, model, "paragraph", device, *fonts[:2], single=single)
        self.name = rules.MAIN+("_single" if single else "_checked")

    def read(self, path):
        result = self.reader.read(path)
        reg = self.reader.reader.reader
        with Image.open(path) as image:
            notes, outcomes = inspect(image, result["prior_text"], result["pred"], result["support_edits"],
                                      self.library, reg.tok, reg.limit)
        chosen = outcomes[rules.MAIN]
        return dict(result, method=self.name, requested=self.name, support_text=result["pred"],
                    font_evidence=notes, font_edits=chosen["edits"], font_refused=chosen["refused"],
                    pred=chosen["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--single", action="store_true")
    cli.add_argument("--references", nargs=4, type=Path, required=True)
    cli.add_argument("images", nargs="+", type=Path)
    opts = cli.parse_args()
    if not all(p.is_file() for p in opts.references+opts.images):
        cli.error("Missing image or font")
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    config = load_config(opts.config)
    torch.manual_seed(config["seed"])
    runner = FontReader(config, opts.model, opts.device, opts.references, single=opts.single)
    for j, p in enumerate(opts.images):
        print(json.dumps(dict(index=j, **runner.read(p)), ensure_ascii=False), flush=True)
