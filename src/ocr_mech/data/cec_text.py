"""Paired OCR reference images with shared character positions outside edits."""
from difflib import SequenceMatcher
from itertools import zip_longest

from PIL import Image, ImageDraw
from .context_pairs import font


def render_pair(left, right):
    face = font(24)
    width, line = 1024, 36
    x, y = 16, line
    items = []
    for _, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        for chars in zip_longest(left[a:b], right[c:d], fillvalue=""):
            if chars == ("\n", "\n"):
                x, y = 16, y + line
                continue
            chars = tuple(" " if ch.isspace() else ch for ch in chars)
            advance = max(map(face.getlength, chars))
            if x + advance > width - 16:
                x, y = 16, y + line
            items.append((x, y, chars))
            x += advance
    result = []
    for side in (0, 1):
        im = Image.new("RGB", (width, y + 16), "white")
        draw = ImageDraw.Draw(im)
        for x0, y0, chars in items:
            draw.text((x0, y0), chars[side], font=face, fill="black", anchor="ls")
        result.append(im)
    return result
