#!/usr/bin/env python3
"""Remove a redundant start-of-cell marker only if the grid and remaining rows support it."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d
import torch

from read_checked import CheckedReader
from run_hncd_config import load_config
from ocr_mech.interventions.view_replay import well_formed_table
from ocr_mech.report.evidence_tables import MODELS


MARK = "<fcel>"
PAIR = MARK + "<ecel>"
TAG = re.compile(r"<[felux]cel>")


def repair(text):
    """Admit exactly one deletion. No content, spaces or empty-cell tokens may be removed."""
    rows = text.strip().split("<nl>")
    if (PAIR not in text or "<table" in text.lower() or rows.pop() or len(rows) < 2
            or any(not TAG.match(r.strip()) for r in rows)):
        return None
    counts = [len(TAG.findall(r)) for r in rows]
    cols = min(counts)
    if cols < 2 or sorted(counts) != [cols]*(len(rows)-1) + [cols+1]:
        return None
    row = counts.index(cols+1)
    if rows[row].count(PAIR) != 1:
        return None
    i = text.index(PAIR, sum(len(r)+4 for r in rows[:row]) + len(text)-len(text.lstrip()))
    out = text[:i]+text[i+len(MARK):]
    if not well_formed_table(out):
        return None
    return dict(candidate=out, row=row, columns=cols, removed_at=i)


def vertical_rules(image):
    """Estimate a fully ruled column count from local vertical continuity, without text."""
    gray = np.asarray(image.convert("L"), dtype=float)
    h, w = gray.shape
    if h < 12 or w < 24:
        return []
    cutoff = min(165, np.percentile(gray, 90)-75)
    radius = max(1, min(5, round(h/160)))
    support = maximum_filter1d(gray < cutoff, 2*radius+1, axis=1).mean(0)
    x = np.flatnonzero(support >= .75)
    if not len(x):
        return []
    pieces = np.split(x, np.flatnonzero(np.diff(x) > 2)+1)
    loc = [int(round(float(np.median(v)))) for v in pieces]
    if (len(loc) < 3 or loc[0] > .08*w or loc[-1] < .92*w
            or min(np.diff(loc)) < max(8, 3*radius) or max(map(len, pieces)) > 6*radius+7):
        return []
    return loc


def check(image, text):
    attempt = repair(text)
    if not attempt:
        return dict(pred=text, status="unchanged")
    lines = vertical_rules(image)
    ok = len(lines) == attempt["columns"]+1
    return dict(pred=attempt["candidate"] if ok else text, rules=lines,
                status="removed" if ok else "no_grid", **attempt)


class WidthReader(CheckedReader):
    def __init__(self, cfg, model, device="cuda:0"):
        super().__init__(cfg, model, "table", device)

    def read(self, path):
        result = super().read(path)
        prior = result["pred"]
        with Image.open(path) as image:
            review = check(image.convert("RGB"), prior)
        return dict(result, requested="table_width", method="table_width", before_width=prior,
                    pred=review.pop("pred"), width_check=review)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    reader = WidthReader(cfg, args.model, args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path)), ensure_ascii=False), flush=True)
