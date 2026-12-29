"""Recognize two common renderings of a margin label without changing body text."""

from __future__ import annotations

from .tagged_lines import attach, extract


def standardize(text, labels):
    """Replace only exact bracket variants of a label we placed on this image."""
    for token in labels:
        if len(token) != 3 or token[0] != "[" or token[2] != "]" or token[1] not in "0123456789":
            raise ValueError("Expected labels of the form [d]")
        for number in (token[1], chr(ord(token[1]) + 0xFEE0)):
            for left, right in (("【", "】"), ("［", "］"), ("[", "]")):
                text = text.replace(left + number + right, token)
    return text


def parse(text, labels):
    """Return rows in caller label order. An absent ID gives an empty answer."""
    cleaned = standardize(text, labels)
    return [extract(cleaned, token, labels, supplied=False) for token in labels]


def scan(ctx, image, centers, labels, font, *, width=99, size=42, limit=160):
    """Use a single native OCR decode on the marked document. No prefix is forced."""
    marked = attach(image, centers, labels, font, width=width, size=size)
    raw = next(ctx.greedy(ctx.prepare([marked], "text"), limit))
    return dict(rows=parse(raw["pred"], labels), raw=raw["pred"], truncated=raw["truncated"])
