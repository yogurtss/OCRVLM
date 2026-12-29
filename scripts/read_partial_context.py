#!/usr/bin/env python3
"""Keep printed words at their original positions but withhold intervening text."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from read_paragraph_gaps import GapReader
from run_hncd_config import load_config
from ocr_mech.interventions.printed_words import WORDS
from ocr_mech.metrics import partial_context as alignment
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "alternate"


def spans(values, gap):
    units = np.flatnonzero(values)
    if not len(units):
        return []
    runs = np.split(units, np.flatnonzero(np.diff(units) > gap) + 1)
    return [(int(g[0]), int(g[-1])+1) for g in runs]


def tiles(image):
    """Tile the image using row projections and gaps, without an OCR engine or prompt."""
    gray = np.asarray(image.convert("L"), dtype=float)
    height, width = gray.shape
    cutoff = min(195.0, np.percentile(gray, 90) - 55)
    dark = gray < cutoff
    if min(height, width) < 6 or dark.mean() > .4 or cutoff < 60:
        return []
    rows = [(x, y) for x, y in spans(dark.sum(1) >= max(1, round(width/320)), 1) if y-x >= 5]
    if not 1 <= len(rows) <= 32:
        return []
    out = []
    for i, (a, b) in enumerate(rows):
        top = (a + rows[i-1][1])//2 if i else 0
        bottom = (b + rows[i+1][0])//2 if i+1 < len(rows) else height
        groups = spans(dark[a:b].any(0), max(2, round(.22*(b-a))))
        cuts = [0, *((u+v)//2 for (_, u), (v, _) in zip(groups, groups[1:])), width]
        out.extend((x, top, y, bottom) for x, y in zip(cuts, cuts[1:]))
    return out if 6 <= len(out) <= 512 else []


def partitions(image, boxes, kind):
    """Each pixel belongs to exactly one part, always at its original integer coordinates."""
    if kind not in alignment.SPLITS or len(boxes) < 2:
        raise ValueError("Expected a valid nonempty reading layout")
    n = 3 if kind == "thirds" else 2
    image = image.convert("RGB")
    background = np.median(np.asarray(image).reshape(-1, 3), axis=0).astype(np.uint8)
    parts = [Image.new("RGB", image.size, tuple(map(int, background))) for _ in range(n)]
    for i, box in enumerate(boxes):
        which = int(2*i >= len(boxes)) if kind == "contiguous" else i % n
        parts[which].paste(image.crop(box), box)
    return parts


def required(method):
    if method not in alignment.METHODS:
        raise ValueError("Unknown method")
    return ("alternate", "thirds") if method == "confirmed" else (method,)


class PartialReader(GapReader):
    @torch.inference_mode()
    def read(self, path, method=PRIMARY, *, controls=False):
        with Image.open(path) as im:
            image = im.convert("RGB")
        adapter = self.decoder.adapter
        blocks = alignment.SPLITS if controls else required(method)
        policies = alignment.METHODS if controls else (method,)

        def generate(rgb):
            item = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
            batch = adapter.prepare(rgb, item)
            out, size, _ = self.decoder.decode(batch, "text", self.limit, "baseline")
            return dict(pred=out, tokens=size, capped=size >= self.limit,
                        grid=batch["image_grid_thw"][0].tolist())

        raw = generate(image)
        text = raw["pred"]
        results = {}
        boxes = []
        if not raw["capped"] and "�" not in text and WORDS.search(text):
            boxes = tiles(image)
        if boxes:
            for kind in blocks:
                results[kind] = [generate(v) for v in partitions(image, boxes, kind)]
                if any(v["grid"] != raw["grid"] for v in results[kind]):
                    raise ValueError("Image grid changed")
        decisions = {k: alignment.reconcile(text, results, adapter.tok, self.limit, k) for k in policies}
        return dict(pred=decisions[method]["pred"], decisions=decisions, original=raw, views=results,
                    tiles=len(boxes), requested=method, forwards=1+sum(map(len, results.values())))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, choices=MODELS)
    cli.add_argument("--method", choices=alignment.METHODS, default=PRIMARY)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("images", nargs="+", type=Path)
    args = cli.parse_args()
    cfg = load_config(args.config)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    torch.manual_seed(cfg["seed"])
    reader = PartialReader(cfg, args.model, args.device)
    for index, p in enumerate(args.images):
        print(json.dumps(dict(index=index, **reader.read(p, args.method)), ensure_ascii=False), flush=True)
