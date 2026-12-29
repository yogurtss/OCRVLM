#!/usr/bin/env python3
"""Require a word's other letters to line up before accepting two visual witnesses."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import read_glyph_neighbors as prior
from run_hncd_config import load_config
from ocr_mech.metrics import glyph_neighbors as glyphs
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "matched"
CHECKS = (prior.PRIMARY, "majority", "margin", PRIMARY)


def confirm(points, similarities, changes):
    """For a placement check, let each other letter vote once. Ignore repeated spellings."""
    if similarities.shape != (len(points), len(points)) or not np.isfinite(similarities).all():
        raise ValueError("Expected a finite score for each pair")
    order = {p.index: i for i, p in enumerate(points)}
    if len(order) != len(points):
        raise ValueError("Repeated character index")
    labels = np.array([p.symbol for p in points])
    spellings = np.array([p.word for p in points])
    boxes = defaultdict(list)
    for i, p in enumerate(points):
        boxes[p.rect].append(i)
    out = []
    for e in changes:
        i = order[e["index"]]
        if e["old"] != points[i].symbol or list(points[i].rect) != e["box"]:
            raise ValueError("Wrong source for a match")
        others = [j for j in boxes[points[i].rect] if j != i]
        votes = 0
        for j in others:
            valid = spellings != spellings[j]
            same = labels == labels[j]
            agreeing = similarities[j, valid & same].max(initial=0)
            competing = similarities[j, valid & ~same].max(initial=0)
            votes += int(agreeing >= .95 and agreeing > competing)
        out.append(dict(e, supports=votes, other_letters=len(others)))
    return out


def keep(edit, method):
    if method not in CHECKS:
        raise ValueError("Unknown letter check")
    majority = 2*edit["supports"] > edit["other_letters"]
    margin = 2*(1-edit["best"]) < 1-edit["native"]
    if method == PRIMARY:
        return margin and majority
    return {prior.PRIMARY: True, "majority": majority, "margin": margin}[method]


def examine(image, text, tokenizer, limit, advance, *, controls=False):
    points, changes = [], []
    if "�" not in text and len(tokenizer.encode(text, add_special_tokens=False)) < limit:
        pixels = np.asarray(image.convert("RGB"))
        points, em = glyphs.sites(pixels, text, advance)
        if 10 <= len(points) <= 1024:
            scores = glyphs.similarities(pixels, points, em)
            candidates = glyphs.evidence(points, scores, em, advance)
            changes = confirm(points, scores, [e for e in candidates if prior.allows(e, prior.PRIMARY)])
        else:
            points = []
    results = {}
    for method in CHECKS if controls else (PRIMARY,):
        edits = [e for e in changes if keep(e, method)]
        results[method] = prior.apply(text, edits, tokenizer, limit)
    return dict(before=text, sites=len(points), offers=changes, results=results)


class MatchedReader(prior.NeighborReader):
    def read(self, path):
        initial = self.reader.read(path)
        if self.base == "original" and (initial["pp6_configured"] or initial["pp6_forwards"]):
            raise ValueError("Auxiliary reader used in the single-model comparison")
        with Image.open(path) as image:
            details = examine(image, initial["pred"], self.reader.decoder.adapter.tok,
                              self.limit, self.advance)
        return dict(model=initial["model"], scope="paragraph", method=PRIMARY, base=self.base,
                    pp6_forwards=initial["pp6_forwards"], pred=details["results"][PRIMARY]["pred"],
                    **details)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", required=True, choices=MODELS)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--base", choices=prior.BASES, default="original")
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = MatchedReader(cfg, args.model, args.device, args.font, args.base)
    for j, path in enumerate(args.images):
        print(json.dumps(dict(index=j, **reader.read(path)), ensure_ascii=False), flush=True)
