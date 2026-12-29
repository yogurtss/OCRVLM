"""Matched canvas interventions using real line crops, for mechanism tests only."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..interventions.line_scope import dominant_band, letters
from .server import read_rows

WIDTH = 960
HEIGHT = 144
LINE = 64
LEVELS = ("clean", "quarter", "half", "three_quarters", "full", "mirror")


def choose_pairs(bench: Path, n=48, seed=20261227):
    """Each source block is used once. Selection never reads OCR predictions."""
    rows = [
        row
        for name in ("hwdb_check", "hwdb_repeat")
        for row in read_rows(bench / "public_mini" / (name + ".jsonl"))
    ]
    seen, selected = set(), []
    for row in sorted(rows, key=lambda r: sha256(f"{seed}/{r['sample_id']}".encode()).digest()):
        if row["group_id"] in seen or len(letters(row["gt"])) < 15:
            continue
        with Image.open(bench / row["image"]) as im:
            if sha256(im.convert("RGB").tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Unexpected pixels for {row['sample_id']}")
            band = dominant_band(im, row["gt"])
        if band is None or band.secondary or band.retained < 0.95:
            continue
        selected.append(row)
        seen.add(row["group_id"])
        if len(selected) == n * 2:
            return list(zip(selected[:n], selected[n:], strict=True))
    raise ValueError(f"Only {len(selected)} eligible blocks for {n} pairs")


def line_strip(image):
    """Normalize the page background and fit the ink of one row to a fixed strip."""
    gray = np.asarray(image.convert("L"), dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    scale = max(1, np.percentile(gray, 80) - np.percentile(gray, 1))
    norm = np.clip(255 + (gray - np.percentile(gray, 80)) * 224 / scale, 0, 255)
    ink = (norm < 160).sum(axis=1)
    ys = np.flatnonzero(ink >= max(3, 0.08 * ink.max()))
    if len(ys) < 2:
        raise ValueError("Empty strip")
    region = Image.fromarray(norm[ys[0] : ys[-1] + 1].astype(np.uint8))
    return region.resize((WIDTH, LINE), Image.Resampling.LANCZOS).convert("RGB")


def canvases(target, donor):
    """Change only pixels at the lower edge. The mirror preserves every row histogram."""
    a, b = line_strip(target), line_strip(donor)
    base = Image.new("RGB", (WIDTH, HEIGHT), "white")
    base.paste(a, (0, 8))
    views = []
    for n in (0, 1, 2, 3, 4, 3):
        canvas = base.copy()
        source = ImageOps.mirror(b) if len(views) == 5 else b
        canvas.paste(source, (0, HEIGHT - n * LINE // 4))
        views.append(canvas)
    return views
