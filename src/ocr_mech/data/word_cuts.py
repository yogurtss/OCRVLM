"""Move the visual break independently of the token break, keeping the disputed cell fixed."""

from __future__ import annotations

from hashlib import sha256

from PIL import Image, ImageDraw, ImageFont

from .faithful_words import letter_index

FONT = "DejaVuSansMono.ttf"
CELL, GAP, HEIGHT, PAD = 14, 24, 30, 4


def positions(length, index):
    """Two breaks on the longer side. Never move a break across the disputed character."""
    if length < 5 or not 0 <= index < length:
        raise ValueError("Invalid word or cell")
    right = length - index - 1 >= index
    if right:
        return index + 1, index + 1 + (length - index - 1) // 2
    return index, index - index // 2


def render_pair(regular, changed):
    index = letter_index(regular, changed)
    if index is None:
        raise ValueError("Need a minimal pair of ASCII words")
    cuts = positions(len(regular), index)
    font = ImageFont.truetype(FONT, 20)
    width = 2 * PAD + len(regular) * CELL
    images = []
    # Order is near, distant and outside for each of the two spellings.
    for word in (regular, changed):
        base = Image.new("L", (width, HEIGHT), 255)
        for i, char in enumerate(word):
            tile = Image.new("L", (CELL, HEIGHT), 255)
            ImageDraw.Draw(tile).text((1, 2), char, font=font, fill=0)
            base.paste(tile, (PAD + i * CELL, 0))
        for x in (PAD + cuts[0] * CELL, PAD + cuts[1] * CELL, 0 if cuts[0] <= index else width):
            view = Image.new("L", (width + GAP, HEIGHT), 255)
            view.paste(base.crop((0, 0, x, HEIGHT)), (0, 0))
            view.paste(base.crop((x, 0, width, HEIGHT)), (x + GAP, 0))
            if view.crop((0, 0, x, HEIGHT)).tobytes() != base.crop((0, 0, x, HEIGHT)).tobytes():
                raise ValueError("Left side changed")
            if (
                view.crop((x + GAP, 0, width + GAP, HEIGHT)).tobytes()
                != base.crop((x, 0, width, HEIGHT)).tobytes()
            ):
                raise ValueError("Right side changed")
            images.append(view.convert("RGB"))
    start = PAD + CELL * index + (GAP if cuts[0] <= index else 0)
    rect = (start, 0, start + CELL, HEIGHT)
    cells = [im.crop(rect).tobytes() for im in images]
    if len(set(cells[:3])) != 1 or len(set(cells[3:])) != 1 or cells[0] == cells[3]:
        raise ValueError("Target cell shifted or indistinguishable")
    for old, new in zip(images[:3], images[3:], strict=True):
        masked = new.copy()
        masked.paste(old.crop(rect), rect)
        if masked.tobytes() != old.tobytes():
            raise ValueError("Other cells differ between spellings")
    return images, dict(
        index=index,
        cuts=list(cuts),
        cell=list(rect),
        checksums=[sha256(im.tobytes()).hexdigest() for im in images],
    )
