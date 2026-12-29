#!/usr/bin/env python3
"""Validate the final spelling changes with the page's typeface and other printed words."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from read_glyph_neighbors import apply
from read_checked import METHODS
import read_word_residual as prior
from run_hncd_config import load_config
from ocr_mech.metrics import print_support as rules
from ocr_mech.report.evidence_tables import MODELS


class SupportReader:
    def __init__(self, cfg, model, scope, device, font=None, alternative=None, *, single=False):
        self.reader = prior.ResidualReader(cfg, model, scope, device, font, alternative, single=single)
        self.name = rules.MAIN+("_single" if single else "_checked")

    def read(self, path):
        result = self.reader.read(path)
        reg = self.reader.reader
        if reg.scope != "paragraph":
            return dict(result, requested=self.name)
        source, previous = result["prior_text"], result["pred"]
        notes = []
        if source != previous:
            with Image.open(path) as image:
                notes = rules.evidence(image, source, previous, reg.engine)
        output = apply(source, rules.select(source, previous, notes), reg.tok, reg.limit)
        return dict(result, requested=self.name, method=self.name, residual_text=previous,
                    support_evidence=notes, support_edits=output["edits"], support_refused=output["refused"],
                    pred=output["pred"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--scope", choices=METHODS, default="paragraph")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--single", action="store_true", help="One VLM pass without PP6")
    cli.add_argument("--font", type=Path)
    cli.add_argument("--alternative", type=Path)
    cli.add_argument("images", type=Path, nargs="+")
    opts = cli.parse_args()
    if not all(p.is_file() for p in opts.images):
        cli.error("Missing input image")
    if opts.scope == "paragraph" and not all(p and p.is_file() for p in [opts.font, opts.alternative]):
        cli.error("Supply two local font files")
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    config = load_config(opts.config)
    torch.manual_seed(config["seed"])
    app = SupportReader(config, opts.model, opts.scope, opts.device, opts.font, opts.alternative,
                        single=opts.single)
    for i, file in enumerate(opts.images):
        print(json.dumps(dict(index=i, **app.read(file)), ensure_ascii=False), flush=True)
