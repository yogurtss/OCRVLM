"""Reconstruct line crops and paired margins from word and field boxes on FUNSD pages."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from ..interventions.line_scope import Band

MARGIN = 0.8
CONDITIONS = ("wide", "tight", "blank", "top_only", "bottom_only", "fixed")


def coverage(rect, word):
    """Fraction of a word's (half-open) bounding rectangle lying inside a crop."""
    x, y, r, b = rect
    lft, top, right, bottom = word
    w = max(0, min(r, right) - max(x, lft))
    h = max(0, min(b, bottom) - max(y, top))
    return w * h / max(1, (right - lft) * (bottom - top))


def fields(form, size):
    """Select all eligible annotated entities, without using recognizer predictions."""
    width, height = size
    for idx, entity in enumerate(form):
        x, y, r, b = entity["box"]
        words = entity["words"]
        h = b - y
        if h < 10 or len(words) < 3 or len(entity["text"]) < 12:
            continue
        if entity["text"].split() != [w["text"] for w in words]:
            continue
        if not all(y + 0.2 * h <= sum(w["box"][1::2]) / 2 <= b - 0.2 * h for w in words):
            continue
        margin = round(h * MARGIN)
        tight = (x - 2, y - 2, r + 2, b + 2)
        wide = (x - 2, y - margin, r + 2, b + margin)
        if wide[0] < 0 or wide[1] < 0 or wide[2] > width or wide[3] > height:
            continue
        if (r - x + 4) < 5 * (h + 2 * margin):
            continue
        if any(coverage(tight, w["box"]) != 1 for w in words):
            continue
        others = [
            w for j, e in enumerate(form) if j != idx for w in e["words"] if w["text"].strip()
        ]
        if any(coverage(tight, w["box"]) > 0.15 for w in others):
            continue
        margins = {
            "top": (wide[0], wide[1], wide[2], tight[1]),
            "bottom": (wide[0], tight[3], wide[2], wide[3]),
        }
        support = {
            side: [
                dict(text=w["text"], coverage=f)
                for w in others
                if (f := coverage(box, w["box"])) > 0
            ]
            for side, box in margins.items()
        }
        fraction = max((w["coverage"] for ws in support.values() for w in ws), default=0.0)
        yield dict(
            index=idx,
            tight=tight,
            wide=wide,
            support=support,
            fraction=fraction,
            stratum="clear" if not fraction else ("neighbor" if fraction >= 0.5 else "partial"),
            gt=entity["text"],
        )


def paired_images(image, field):
    """Leave the original central pixel strip untouched under all margin manipulations."""
    crop = image.crop(field["wide"]).convert("RGB")
    pixels = np.asarray(crop)
    bg = np.median(pixels.reshape(-1, 3), axis=0).astype(np.uint8)
    start, stop = [y - field["wide"][1] for y in field["tight"][1::2]]
    if not 0 < start < stop < crop.height:
        raise ValueError("Center strip is not inside the crop")
    controls = {"wide": crop, "tight": image.crop(field["tight"]).convert("RGB")}
    for condition in ("blank", "top_only", "bottom_only"):
        copy = pixels.copy()
        if condition != "top_only":
            copy[:start] = bg
        if condition != "bottom_only":
            copy[stop:] = bg
        controls[condition] = Image.fromarray(copy)
    controls["fixed"] = Band(0, 0.2, 0.8, 0, 0.6).isolate(crop)
    return controls


def line_rows(form, image, page, root):
    for field in fields(form, image.size):
        key = f"margin_{page}_{field['index']}"
        for cond, crop in paired_images(image, field).items():
            sid = f"{key}_{cond}"
            path = root / "form_margins" / "crops" / (sid + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(path)
            yield dict(
                sample_id=sid,
                source="funsd_line",
                task="text",
                tier=cond,
                split="test",
                prompt="OCR:",
                lang="en",
                spans=[],
                stratum=field["stratum"],
                group_id="funsd_" + page.split("_")[0],
                quadrant="Q3_degraded_normal",
                gt=field["gt"],
                image=str(path.relative_to(root)),
                pixel_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                meta=dict(
                    field=key,
                    parent_page=page,
                    wide=field["wide"],
                    tight=field["tight"],
                    support=field["support"],
                    fraction=field["fraction"],
                ),
            )
