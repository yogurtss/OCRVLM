"""Paired real word boxes and controlled renderings for single-letter faithfulness."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import digest
from .server import read_rows

GROUPS = {
    "development": ("mini_suite/mini_paddle_dev.jsonl",),
    "regression": ("mini_suite/mini_paddle_lock.jsonl",),
    "repeat": ("full_suite/virgin_tri_task_lock.jsonl", "full_suite/virgin_tri_task_lock_v2.jsonl"),
    "ordinary": ("funsd_pairs/test.jsonl",),
}
FONT = "DejaVuSerif.ttf"


def letter_index(a, b):
    if not a.isascii() or not b.isascii() or not a.isalpha() or not b.isalpha():
        return None
    if len(a) != len(b) or len(a) < 5:
        return None
    positions = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return positions[0] if len(positions) == 1 else None


def matched_words(visible, prior, size=16):
    """Identical positions, identical advance at the disputed letter, no kerning across cells."""
    idx = letter_index(visible, prior)
    if idx is None:
        raise ValueError("Need one changed ASCII letter")
    font = ImageFont.truetype(FONT, size)
    # Equal advances for the two letters preserve all other locations including the suffix.
    advances = [
        int(np.ceil(max(font.getlength(x), font.getlength(y))))
        for x, y in zip(visible, prior, strict=True)
    ]
    margin = 2
    left = margin + sum(advances[:idx])
    right = left + advances[idx]
    h = sum(font.getmetrics()) + 2 * margin
    base = Image.new("L", (sum(advances) + 2 * margin, h), 255)
    draw = ImageDraw.Draw(base)
    for i, ch in enumerate(visible):
        if i != idx:
            draw.text((margin + sum(advances[:i]), margin), ch, font=font, fill=0)

    def render(text):
        cell = Image.new("L", (advances[idx], h), 255)
        glyph = text[idx]
        dx = (advances[idx] - font.getlength(glyph)) / 2
        ImageDraw.Draw(cell).text((dx, margin), glyph, font=font, fill=0)
        im = base.copy()
        im.paste(cell, (left, 0))
        return im.convert("RGB")

    return render(visible), render(prior), (left, 0, right, h)


def make(root, im, key, page, gt, alternative, kind, **meta):
    image = im.convert("RGB")
    path = root / "word_regions" / "crops" / (key + ".png")
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)
    return dict(
        sample_id=key,
        group_id=page,
        gt=gt,
        alternative=alternative,
        kind=kind,
        image=str(path.relative_to(root)),
        meta=meta,
        pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
    )


def real_words(root, part):
    for filename in GROUPS[part]:
        for r in read_rows(root / filename):
            if r["source"] == "chaos_bench_block":
                with Image.open(root / r["image"]) as image:
                    for j, item in enumerate(r["spans"]):
                        key = r["sample_id"] + f"_w{j}"
                        box = item["bbox_crop"]
                        x, y, u, v = box
                        if not (0 <= x < u <= image.width and 0 <= y < v <= image.height):
                            raise ValueError("Invalid box in historical crop")
                        yield make(
                            root,
                            image.crop(box),
                            key,
                            r["group_id"],
                            item["visible"],
                            item["prior"],
                            "corrupted",
                            parent=r["sample_id"],
                            rect=box,
                        )
            elif part == "ordinary":
                if r["source"] != "funsd_word":
                    raise ValueError("Expected a FUNSD word control")
                with Image.open(root / r["image"]) as image:
                    yield make(
                        root, image, r["sample_id"], r["group_id"], r["gt"], None, r["stratum"]
                    )


def samples(root):
    seen_pages = set()
    for split in GROUPS:
        items = list(real_words(root, split))
        pages = {r["group_id"] for r in items}
        if not items or pages & seen_pages:
            raise ValueError("Missing or overlapping source pages")
        seen_pages.update(pages)
        yield split, items
        if split in ("development", "repeat"):
            rendered = []
            for r in items:
                x, y = r["gt"], r["alternative"]
                if letter_index(x, y) is None:
                    continue
                a, b, box = matched_words(x, y)
                for kind, view, truth, other in (("changed", a, x, y), ("regular", b, y, x)):
                    rendered.append(
                        make(
                            root,
                            view,
                            r["sample_id"] + "_" + kind,
                            r["group_id"],
                            truth,
                            other,
                            kind,
                            pair=r["sample_id"],
                            cell=box,
                        )
                    )
            yield "matched_" + split, rendered


def provenance(root):
    return dict(
        font=digest(Path(ImageFont.truetype(FONT, 16).path)),
        inputs={p: digest(root / p) for batch in GROUPS.values() for p in batch},
    )
