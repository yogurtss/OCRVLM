#!/usr/bin/env python3
"""Run frozen OCR with optional paragraph edits based on registered word images."""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

import read_advance as prior
from run_hncd_config import load_config
from ocr_mech.metrics import registered_edit as rules
from ocr_mech.report.evidence_tables import MODELS


def allowed(tokenizer, limit, text):
    return bool(text and "\ufffd" not in text and len(tokenizer.encode(text, add_special_tokens=False)) < limit)


def review(source, before, observations, tokenizer, limit, methods):
    results = {}
    for method in methods:
        start = source if method == rules.ALONE else before
        claims = observations["initial" if method == "initial" else "registered"]
        edits = []
        if allowed(tokenizer, limit, source) and allowed(tokenizer, limit, start):
            edits = rules.select(claims, source, start, method)
        results[method] = prior.previous.match.prior.apply(start, edits, tokenizer, limit)
    return dict(source=source, before=before, layout=observations["layout"], results=results)


class RegisteredReader:
    def __init__(self, cfg, model, scope, device, font=None, alternative=None, *,
                 single=False, standalone=False):
        arm = rules.ALONE if standalone else rules.MAIN
        self.name = arm+("_single" if single else "_checked")
        self.scope, self.arm = scope, arm
        if scope != "paragraph":
            self.reader = prior.previous.RepairReader(cfg, model, scope, device, font, single=single)
            return
        if font is None or alternative is None:
            raise ValueError("Supply both local typefaces for paragraphs")
        self.engine = rules.Registered([font, alternative])
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if standalone:
            if single:
                self.reader = prior.previous.match.prior.FrozenReader(cfg, model, scope, "baseline", device)
            else:
                self.reader = prior.previous.CheckedReader(cfg, model, scope, device)
            core = self.reader
        else:
            self.reader = prior.AdvanceReader(cfg, model, device, font, single=single)
            core = self.reader.reader.reader.reader
        self.tok = core.decoder.adapter.tok

    def read(self, path):
        result = self.reader.read(path)
        if self.scope != "paragraph":
            return dict(result, requested=self.name)
        before = result["pred"]
        source = before if self.arm == rules.ALONE else result["prior_text"]
        observations = dict(layout=None, registered=[], initial=[])
        if allowed(self.tok, self.limit, source) and allowed(self.tok, self.limit, before):
            with Image.open(path) as image:
                observations = self.engine.observe(image, source)
        answers = review(source, before, observations, self.tok, self.limit, (self.arm,))
        final = answers["results"][self.arm]
        return dict(result, requested=self.name, method=self.name, prior_text=source,
                    before_registration=before, registration=observations,
                    registered_edits=final["edits"], registered_refused=final["refused"], pred=final["pred"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--scope", choices=prior.previous.METHODS, default="paragraph")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--single", action="store_true", help="One VLM generation, no PP6")
    parser.add_argument("--standalone", action="store_true", help="Omit earlier letter and word edits")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--alternative", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.scope == "paragraph" and not all(p and p.is_file() for p in [args.font, args.alternative]):
        parser.error("Supply two installed font files")
    if not all(p.is_file() for p in args.images):
        parser.error("Missing image")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = RegisteredReader(cfg, args.model, args.scope, args.device, args.font, args.alternative,
                              single=args.single, standalone=args.standalone)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
