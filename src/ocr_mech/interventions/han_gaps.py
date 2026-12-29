"""Context-preserving local whitespace for an already proposed Han substitution."""

from __future__ import annotations

import math

from PIL import Image
import torch

from .han_evidence import _compare, disputes, probe
from .word_views import ink_and_background

PATHS = ("literal", "boundary", "space")
METHODS = (
    "gap_local",
    "gap_only",
    "pad_local",
    "literal_local",
    "boundary_local",
    "strong_glyph",
    "ordinary_sum",
    "double_ctc",
    "no_vlm",
)


def views(image, length, box):
    """Keep the disputed cell fixed between inner/outer gaps, each with a matched deletion."""
    original = image.convert("RGB")
    w, h = original.size
    x, top, y, bottom = box
    if not (0 <= x < y <= w and top == 0 and bottom == h and length > 0):
        raise ValueError("Invalid disputed column")
    _, bg = ink_and_background(original)
    gap = max(1, round(w / (2 * length)))
    shape = (w + 2 * gap, h)
    outside = Image.new("RGB", shape, bg)
    outside.paste(original, (gap, 0))
    inside = Image.new("RGB", shape, bg)
    inside.paste(original.crop((0, 0, x, h)), (0, 0))
    inside.paste(original.crop(box), (x + gap, 0))
    inside.paste(original.crop((y, 0, w, h)), (y + 2 * gap, 0))
    region = (x + gap, 0, y + gap, h)
    removed = []
    for image in (outside, inside):
        if image.crop(region).tobytes() != original.crop(box).tobytes():
            raise ValueError("Disputed cell changed")
        masked = image.copy()
        masked.paste(bg, region)
        removed.append(masked)
    return [outside, inside, *removed]


def encode(ctx, text, j):
    parts = [s for s in (text[:j], text[j], text[j + 1 :]) if s]
    spaced = " ".join(parts)
    outputs = {
        "literal": ctx.encode(text),
        "boundary": [token for part in parts for token in ctx.encode(part)],
        "space": ctx.encode(spaced),
    }
    for name, ids in outputs.items():
        goal = spaced if name == "space" else text
        if not ids or len(ids) > 96 or ctx.tok.decode(ids, skip_special_tokens=True) != goal:
            return None
    return outputs


@torch.inference_mode()
def check(ctx, image, base, other, previous):
    eligible = set(disputes(base, other))
    used = set()
    evidence = []
    for trial in previous["probes"]:
        j = trial["index"]
        if j in used or j not in eligible:
            raise ValueError("Invalid dispute index")
        used.add(j)
        alt = base[:j] + other[j] + base[j + 1 :]
        paths = [encode(ctx, s, j) for s in (base, alt)]
        if any(p is None for p in paths):
            continue
        batch = ctx.prepare(views(image, len(base), trial["column"]), "text")
        grid = batch["image_grid_thw"]
        if not torch.equal(grid, grid[:1].expand_as(grid)):
            raise ValueError("Inconsistent image grid")
        visual = ctx.visual(batch)
        values = {name: _compare(ctx, visual, [p[name] for p in paths]) for name in PATHS}
        evidence.append(
            dict(
                index=j,
                ctc=trial["ctc"],
                original=trial["line"]["full"][0],
                glyph=trial["glyph"]["full"][4],
                changed_paths=sum(p["literal"] != p["boundary"] for p in paths),
                scores=values,
            )
        )
    return evidence


def decisions(item):
    margin = math.log(4)
    c = item["ctc"]
    scores = {k: item["scores"][k]["full"] for k in PATHS}
    if not all(
        math.isfinite(x)
        for x in [
            c,
            item["original"],
            item["glyph"],
            *(v for values in scores.values() for v in values),
        ]
    ):
        raise ValueError("Nonfinite comparison")

    def accepts(path, index=1, local=True):
        values = scores[path]
        return (
            c > margin
            and values[index] > margin
            and (not local or values[index] - values[index + 2] > margin)
        )

    return dict(
        gap_local=accepts("space"),
        gap_only=accepts("space", local=False),
        pad_local=accepts("space", 0),
        literal_local=accepts("literal"),
        boundary_local=accepts("boundary"),
        strong_glyph=min(c, item["glyph"]) > math.log(64),
        ordinary_sum=item["original"] + c > margin,
        double_ctc=item["original"] + 2 * c > margin,
        no_vlm=c > margin,
    )


def apply(base, other, evidence):
    """Use joint decisions, but always return a transcription, including unchanged cases."""
    indices = set(disputes(base, other))
    proposals = {k: list(base) for k in METHODS}
    for item in evidence:
        j = item["index"]
        if j not in indices:
            raise ValueError("Duplicate or unproposed edit")
        indices.remove(j)
        for k, ok in decisions(item).items():
            if ok:
                proposals[k][j] = other[j]
    return {k: "".join(chars) for k, chars in proposals.items()}


@torch.inference_mode()
def transcribe(ctx, ctc, image, base, other):
    trial = probe(ctx, ctc, image, base, other)
    return apply(base, other, check(ctx, image, base, other, trial))["gap_local"]
