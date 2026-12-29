#!/usr/bin/env python3
"""Confirm a proposed change using the part of the word not explained by typesetting."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from read_glyph_neighbors import apply
import read_registered as prior
from read_checked import METHODS
from run_hncd_config import load_config
from ocr_mech.metrics import word_residual as rules
from ocr_mech.report.evidence_tables import MODELS


def decide(source, before, registered, observations, evidence, tokenizer, limit, methods):
    """Use the same budget check on every resulting string, including partial withdrawals."""
    outputs = {}
    for name in methods:
        if name == rules.REFERENCE or (name in rules.GUARDS and registered["refused"]):
            outputs[name] = registered
            continue
        base = source if name == rules.DIRECT else before
        changes = []
        if prior.allowed(tokenizer, limit, base) and prior.allowed(tokenizer, limit, source):
            changes = rules.select(observations, evidence, source, before, registered["edits"], name)
        outputs[name] = apply(base, changes, tokenizer, limit)
    return outputs


class ResidualReader:
    def __init__(self, cfg, model, scope, device, font=None, alternative=None, *, single=False):
        self.reader = prior.RegisteredReader(cfg, model, scope, device, font, alternative, single=single)
        self.name = rules.MAIN+("_single" if single else "_checked")

    def read(self, path):
        row = self.reader.read(path)
        if self.reader.scope != "paragraph":
            return dict(row, requested=self.name)
        changes = row["registered_edits"]
        previous = dict(pred=row["pred"], edits=changes, refused=row["registered_refused"])
        evidence = []
        if changes:
            with Image.open(path) as image:
                evidence = rules.observe(image, row["registration"], self.reader.engine, changes)
        decisions = decide(row["prior_text"], row["before_registration"], previous,
                           row["registration"], evidence, self.reader.tok, self.reader.limit, (rules.MAIN,))
        output = decisions[rules.MAIN]
        return dict(row, requested=self.name, method=self.name, registered_text=row["pred"],
                    residual_evidence=evidence, residual_edits=output["edits"],
                    residual_refused=output["refused"], pred=output["pred"])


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
    app = ResidualReader(config, opts.model, opts.scope, opts.device, opts.font, opts.alternative,
                         single=opts.single)
    for i, file in enumerate(opts.images):
        print(json.dumps(dict(index=i, **app.read(file)), ensure_ascii=False), flush=True)
