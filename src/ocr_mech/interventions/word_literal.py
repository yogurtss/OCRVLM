"""One extra recognition of a word crop and an optional literal output convention."""

from __future__ import annotations

import re

import torch

from .word_support import needs_views, proposed
from .word_views import compact, word_views

METHODS = ("literal", "gap_once", "literal_gap")
_UNDERLINE = re.compile(r"\\\(\\underline\{\\text\{([A-Za-z]+)\}\}\\\)")


def literal(text):
    """Remove a single unambiguous wrapper only from an explicitly requested word."""
    match = _UNDERLINE.fullmatch(text)
    return match[1] if match else text


@torch.inference_mode()
def read_gap(context, image, *, limit=48):
    images, _ = word_views(image)
    return next(context.greedy(context.prepare([images["gap"]], "text"), limit=limit))


def decide(raw, auxiliary, gap):
    """Retain the raw reading on ties, invalid reads or any multi-letter proposal."""
    base = compact(raw["pred"])
    if gap is None or gap["truncated"] or not proposed(raw, auxiliary):
        return base
    word = compact(gap["pred"])
    return auxiliary if word and "�" not in word and word == auxiliary else base


@torch.inference_mode()
def transcribe(context, image, reader, method, *, limit=48):
    if method not in METHODS:
        raise ValueError("Unknown one-gap method")
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    original = compact(raw["pred"])
    result = dict(original=original, original_at_limit=raw["truncated"], transformed_views=0)
    text = original
    if method != "literal":
        aux = compact(reader.read(image)[0])
        result["auxiliary"] = aux
        if needs_views("gap_ctc", raw, aux):
            gap = read_gap(context, image, limit=limit)
            text = decide(raw, aux, gap)
            result.update(transformed_views=1, gap=compact(gap["pred"]), gap_at_limit=gap["truncated"])
    pred = text if method == "gap_once" else literal(text)
    return dict(result, pred=pred, format_removed=pred != text)
