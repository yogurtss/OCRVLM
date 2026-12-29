#!/usr/bin/env python3
"""Read a paragraph and check wide letter disagreements against insertions and deletions."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_ocr_repair as previous
from run_hncd_config import load_config
from ocr_mech.metrics import advance_check as rules
from ocr_mech.report.evidence_tables import MODELS


def review(image, source, before, templates, engine, tok, limit, *, controls=False):
    proposed = []
    if ("\ufffd" not in source and len(tok.encode(source, add_special_tokens=False)) < limit
            and len(tok.encode(before, add_special_tokens=False)) < limit):
        proposed = rules.observe(image, source, before, templates, engine, controls=controls)
    methods = rules.METHODS if controls else (rules.MAIN,)
    outputs = {}
    for method in methods:
        edits = rules.select(proposed, method)
        outputs[method] = previous.match.prior.apply(before, edits, tok, limit)
    return dict(source=source, before=before, proposals=proposed, results=outputs)


class AdvanceReader:
    def __init__(self, cfg, model, device, font, *, single=False):
        self.reader = previous.RepairReader(cfg, model, "paragraph", device, font, single=single)
        self.name = "advance_single" if single else "advance_checked"

    def read(self, path):
        parent = self.reader
        old = parent.read(path)
        tok = parent.reader.reader.decoder.adapter.tok
        with Image.open(path) as image:
            record = review(image, old["prior_text"], old["pred"], parent.templates, parent.engine,
                            tok, parent.reader.limit)
        choice = record["results"][rules.MAIN]
        return dict(old, requested=self.name, method=self.name, word_fit=record["before"],
                    advance_proposals=record["proposals"], advance_edits=choice["edits"],
                    advance_refused=choice["refused"], pred=choice["pred"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--single", action="store_true", help="Generate only once, without PP6")
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if not args.font.is_file() or not all(p.is_file() for p in args.images):
        parser.error("Local font file and paragraph images required")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = AdvanceReader(cfg, args.model, args.device, args.font, single=args.single)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
