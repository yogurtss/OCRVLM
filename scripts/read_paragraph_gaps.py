#!/usr/bin/env python3
"""Re-read an entire paragraph with local spacing changes using just the frozen VLM."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from run_hncd_config import load_config
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions.printed_words import WORDS
from ocr_mech.interventions.word_consensus import revise
from ocr_mech.interventions.word_views import one_edit, slot
from ocr_mech.report.evidence_tables import MODELS


VIEWS = ("outside", "inside", "distributed")
MODES = (*VIEWS, "agree")
PRIMARY = "agree"


def ink_runs(active, width):
    ink = np.flatnonzero(active)
    if not len(ink):
        return []
    return [(int(v[0]), int(v[-1])+1) for v in np.split(ink, np.where(np.diff(ink) > width)[0]+1)]


def spaces(gray):
    """Estimate word-like runs from per-row valleys without a text detector."""
    h, w = gray.shape
    cut = min(195, np.percentile(gray, 90) - 55)
    ink = gray < cut
    if min(h, w) < 6 or ink.mean() > 0.4 or cut < 60:
        return []
    rows = [(a, b) for a, b in ink_runs(ink.sum(axis=1) >= max(1, round(w/320)), 1) if b-a >= 5]
    if not 1 <= len(rows) <= 32:
        return []
    plan = []
    for i, (a, b) in enumerate(rows):
        height = b-a
        # Cuts in letter sequences can cross faint strokes. Preserve all original columns.
        mass = np.maximum(0, 215.0-gray[a:b])
        words = ink_runs(ink[a:b].any(0), max(2, round(0.16*height)))
        segments = []
        for j, (x, y) in enumerate(words):
            length = y-x
            if not 1.55*height <= length <= 12*height or length < 8:
                continue
            start = (words[j-1][1]+x)//2 if j else 0
            stop = (y+words[j+1][0])//2 if j+1 < len(words) else w
            region = mass[:, x:y]
            middle = x + slot(region, length/2, 0.22*length)
            points = sorted({x + slot(region, length*f, 0.10*length) for f in (0.25, 0.5, 0.75)})
            segments.append(dict(outside=[start, stop], inside=[middle], distributed=points))
        if segments:
            top = (a + rows[i-1][1])//2 if i else 0
            bottom = (b + rows[i+1][0])//2 if i+1 < len(rows) else h
            plan.append((top, bottom, max(3, round(0.8*height)), segments))
    return plan


def layout(width, amount, regions, view):
    """The ith segment occupies the same expanded interval under all three conditions."""
    inserted = defaultdict(int)
    for item in regions:
        sites = item[view]
        for i, pos in enumerate(sites):
            inserted[pos] += round((i+1)*amount/len(sites)) - round(i*amount/len(sites))
    at = used = 0
    for stop, gap in sorted(inserted.items()):
        if not at <= stop <= width:
            raise ValueError("Unexpected column cut")
        if at < stop:
            yield at, stop, at+used
        at, used = stop, used+gap
    if at < width:
        yield at, width, at+used
    if used != amount*len(regions):
        raise ValueError("Inconsistent extra width")


def transform(image, views=VIEWS):
    """Insert background columns within horizontal bands. Never delete source pixels."""
    if not views or not set(views) <= set(VIEWS):
        raise ValueError("Unknown paragraph intervention")
    image = image.convert("RGB")
    w, h = image.size
    plan = spaces(np.asarray(image.convert("L"), dtype=float))
    extra = max((budget*len(parts) for _, _, budget, parts in plan), default=0)
    if not extra or extra > 0.6*w:
        return {}, dict(bands=len(plan), segments=0, width=0)
    pixels = np.asarray(image)
    bg = tuple(map(int, np.median(pixels.reshape(-1, 3), axis=0)))
    out = {}
    for mode in views:
        dest = Image.new("RGB", (w+extra, h), bg)
        bottom = 0
        for a, b, budget, parts in plan:
            if bottom < a:
                dest.paste(image.crop((0, bottom, w, a)), (extra//2, bottom))
            offset = (extra-budget*len(parts))//2
            for x, y, at in layout(w, budget, parts, mode):
                dest.paste(image.crop((x, a, y, b)), (offset+at, a))
            bottom = b
        if bottom < h:
            dest.paste(image.crop((0, bottom, w, h)), (extra//2, bottom))
        out[mode] = dest
    return out, dict(bands=len(plan), segments=sum(len(r[-1]) for r in plan), width=extra)


def compact(text):
    return re.sub("[^A-Za-z0-9]", "", text)


def matches(text, left, right, old):
    """Ignore spacing and punctuation for alignment, retaining case and both flanks."""
    search = r"(?=" + left + r"([A-Za-z]{" + str(len(old)) + "})" + right + ")"
    for hit in re.finditer(search, text):
        word = hit[1]
        if word == old:
            yield hit.span(1), old
            continue
        k = one_edit(old, word)
        if k is not None and word[k].islower() == old[k].islower():
            yield hit.span(1), word


def proposed(raw, trial):
    """Map a unique single-letter change back to a unique source word."""
    left_side, right_side = compact(raw), compact(trial)
    candidates = []
    for word in WORDS.finditer(raw):
        old = word[0]
        start = len(compact(raw[:word.start()]))
        end = start + len(old)
        left = left_side[max(0, start-4):start]
        right = left_side[end:end+4]
        if len(left) + len(right) < 4:
            continue
        if list(matches(left_side, left, right, old)) != [((start, end), old)]:
            continue
        found = list(matches(right_side, left, right, old))
        if len(found) != 1:
            continue
        (a, b), new = found[0]
        candidates.append((a, b, dict(start=word.start(), end=word.end(), old=old, new=new)))
    # Keep matching words as order constraints, too.
    return [edit for i, (a, b, edit) in enumerate(candidates)
            if edit["old"] != edit["new"] and
            all(v <= a for _, v, _ in candidates[:i]) and all(u >= b for u, _, _ in candidates[i+1:])]


def combine(raw, transcripts, tokenizer, limit, mode):
    required = ("inside", "distributed") if mode == PRIMARY else (mode,)
    if mode not in MODES:
        raise ValueError("Unknown spelling reader")
    options = [proposed(raw, transcripts[k]) if transcripts.get(k) else [] for k in required]
    edits = [e for e in options[0] if all(e in s for s in options[1:])]
    if edits:
        pred = revise(raw, edits)
        ids = tokenizer.encode(pred, add_special_tokens=False)
        if ids and len(ids) < limit and tokenizer.decode(ids, skip_special_tokens=True) == pred:
            return dict(pred=pred, edits=edits, refused=False)
    return dict(pred=raw, edits=[], refused=bool(edits))


class GapReader:
    def __init__(self, cfg, model, device="cuda:0"):
        self.decoder = FrozenReader(cfg, model, "paragraph", "baseline", device).decoder
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if self.decoder.line_ctc is not None:
            raise ValueError("Expected a single-model reader")

    @torch.inference_mode()
    def read(self, path, mode=PRIMARY, *, controls=False):
        with Image.open(path) as source:
            image = source.convert("RGB")
        modes = MODES if controls else (mode,)
        views = VIEWS if controls else (("inside", "distributed") if mode == PRIMARY else (mode,))
        adapter = self.decoder.adapter

        def generate(rgb):
            batch = adapter.prepare(rgb, dict(task="text", sample_id="crop", source="unknown", quadrant="unknown"))
            text, size, _ = self.decoder.decode(batch, "text", self.limit, "baseline")
            return dict(pred=text, tokens=size, capped=size >= self.limit)

        origin = generate(image)
        raw = origin["pred"]
        trials, geometry = {}, dict(bands=0, segments=0, width=0)
        if not origin["capped"] and "�" not in raw and WORDS.search(raw):
            variants, geometry = transform(image, views)
            trials = {k: generate(v) for k, v in variants.items()}
        valid = {k: r["pred"] for k, r in trials.items() if not r["capped"] and "�" not in r["pred"]}
        outcomes = {k: combine(raw, valid, adapter.tok, self.limit, k) for k in modes}
        return dict(pred=outcomes[mode]["pred"], original=origin, variants=trials, decisions=outcomes,
                    geometry=geometry, requested=mode, forwards=1+len(trials))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--mode", choices=MODES, default=PRIMARY)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    reader = GapReader(config, args.model, args.device)
    for i, path in enumerate(args.images):
        print(json.dumps(dict(index=i, **reader.read(path, args.mode)), ensure_ascii=False), flush=True)
