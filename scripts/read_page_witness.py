#!/usr/bin/env python3
"""Defer to a strong same-image exemplar when the font library contradicts it."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

import read_font_check as previous
from run_hncd_config import load_config
from ocr_mech.report.evidence_tables import MODELS


MAIN = "witness"
THRESHOLDS = {MAIN: .98, "lower": .96, "higher": .99, "either": 0.}


def select(source, proposed, edits, notes, method=MAIN):
    """Only protect a previously approved letter when a distinct word supports it."""
    if method not in THRESHOLDS:
        raise ValueError("Unknown witness strength")
    keep = {v["index"] for v in previous.rules.select(source, proposed, notes)}
    expected = previous.rules.print_support.edits(source, proposed)
    if [{k: v[k] for k in ("index", "old", "new")} for v in edits] != expected:
        raise ValueError("Inconsistent earlier observations")
    for e in edits:
        if e["measured"] and e["peer"] > max(e["own"], THRESHOLDS[method]):
            keep.add(e["index"])
    return [e for e in edits if e["index"] in keep]


class Reader(previous.FontReader):
    def __init__(self, cfg, model, device, fonts, *, single=False):
        super().__init__(cfg, model, device, fonts, single=single)
        self.policy = MAIN+("_single" if single else "_checked")

    def read(self, path):
        observation = super().read(path)
        reg = self.reader.reader.reader
        source = observation["prior_text"]
        allowed = select(source, observation["support_text"], observation["support_edits"],
                         observation["font_evidence"])
        result = previous.support.apply(source, allowed, reg.tok, reg.limit)
        return dict(observation, requested=self.policy, method=self.policy, font_text=observation["pred"],
                    witness_edits=result["edits"], witness_refused=result["refused"], pred=result["pred"])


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
        cli.error("Missing image or reference file")
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    config = load_config(opts.config)
    torch.manual_seed(config["seed"])
    runner = Reader(config, opts.model, opts.device, opts.references, single=opts.single)
    for j, p in enumerate(opts.images):
        print(json.dumps(dict(index=j, **runner.read(p)), ensure_ascii=False), flush=True)
