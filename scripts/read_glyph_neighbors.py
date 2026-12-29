#!/usr/bin/env python3
"""Check letter shapes against different words in the same crop. No vocabulary is required."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image
import torch

from read_checked import CheckedReader
from run_hncd_config import load_config
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.metrics import glyph_neighbors as glyphs
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "peers"
CONTROLS = ("relaxed", "one", "no_width", "elsewhere")
BASES = ("original", "checked")


def allows(item, method):
    if method not in (PRIMARY, *CONTROLS):
        raise ValueError("Unknown shape comparison")
    if item["best"] <= (.96 if method == "relaxed" else .98):
        return False
    if item["width_penalty"] > .10 and method != "no_width":
        return False
    threshold = max(item["native"], item["different"])
    return item["best" if method == "one" else "next"] > threshold


def relocate(selected, points):
    """Move the same substitutions among equal letters. Prefer previously untouched positions."""
    by_letter = defaultdict(list)
    for p in points:
        if len(p.word) >= 4:
            by_letter[p.symbol].append(p)
    used = {e["index"] for e in selected}
    out = []
    for e in selected:
        choices = by_letter[e["old"]]
        if not any(p.index == e["index"] for p in choices):
            raise ValueError("Unknown site for a relocation")
        available = [p for p in choices if p.index not in used]
        if not available:
            out.append(e)
            continue
        after = [p for p in available if p.index > e["index"]]
        p = (after or available)[0]
        out.append(dict(e, index=p.index, box=list(p.rect), center=[p.x, p.baseline],
                        moved_from=e["index"]))
        used.add(p.index)
    return sorted(out, key=lambda x: x["index"])


def apply(text, edits, tokenizer, limit):
    if not edits:
        return dict(pred=text, edits=[], refused=False)
    indices = set()
    chars = list(text)
    for e in edits:
        i, a, b = e["index"], e["old"], e["new"]
        if (not 0 <= i < len(chars) or i in indices or chars[i] != a or a == b
                or any(len(c) != 1 or c not in "abcdefghijklmnopqrstuvwxyz" for c in (a, b))):
            raise ValueError("Inconsistent letter change")
        indices.add(i)
        chars[i] = b
    pred = "".join(chars)
    ids = tokenizer.encode(pred, add_special_tokens=False)
    if not ids or len(ids) >= limit or tokenizer.decode(ids, skip_special_tokens=True) != pred:
        return dict(pred=text, edits=[], refused=True)
    return dict(pred=pred, edits=edits, refused=False)


def verify(image, text, tokenizer, limit, advance, *, controls=False):
    sites, proposals = [], []
    if "�" not in text and len(tokenizer.encode(text, add_special_tokens=False)) < limit:
        sites, proposals = glyphs.examine(image, text, advance)
    results = {}
    for key in (PRIMARY, *CONTROLS) if controls else (PRIMARY,):
        selected = [e for e in proposals if allows(e, key)]
        if key == "elsewhere":
            selected = relocate(selected, sites)
        results[key] = apply(text, selected, tokenizer, limit)
    return dict(before=text, sites=len(sites), proposals=len(proposals), results=results)


class NeighborReader:
    def __init__(self, cfg, model, device, font, base="original"):
        self.advance = glyphs.Advances(font)
        self.base = base
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if base == "original":
            self.reader = FrozenReader(cfg, model, "paragraph", "baseline", device)
        elif base == "checked":
            self.reader = CheckedReader(cfg, model, "paragraph", device)
        else:
            raise ValueError("Unknown starting point")

    def read(self, path):
        out = self.reader.read(path)
        if self.base == "original" and (out["pp6_configured"] or out["pp6_forwards"]):
            raise ValueError("The single-model comparison cannot use an auxiliary recognizer")
        with Image.open(path) as image:
            info = verify(image, out["pred"], self.reader.decoder.adapter.tok,
                          self.limit, self.advance)
        return dict(model=out["model"], scope="paragraph", method=PRIMARY, base=self.base,
                    pp6_forwards=out["pp6_forwards"], pred=info["results"][PRIMARY]["pred"],
                    **info)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--base", choices=BASES, default="original")
    cli.add_argument("--font", required=True, type=Path)
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = NeighborReader(cfg, args.model, args.device, args.font, args.base)
    for j, image in enumerate(args.images):
        print(json.dumps(dict(index=j, **reader.read(image)), ensure_ascii=False), flush=True)
