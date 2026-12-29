"""Test whether two agreed readings need an additional one-edit constraint."""

from __future__ import annotations

import torch

from . import word_literal, word_support
from .word_views import compact


def letters(text):
    return text.isascii() and text.isalpha()


def triggers(raw, auxiliary):
    """Preserve the old eligible set, including tokens with internal punctuation."""
    current = compact(raw["pred"])
    early = word_support.proposed(raw, auxiliary)
    new = (
        not raw["truncated"] and "�" not in current and current != auxiliary
        and letters(auxiliary)
    )
    return dict(
        gap_once=early,
        letter_match=early or (new and letters(current)),
        word_match=early or new,
    )


def decisions(raw, auxiliary, gap):
    current = compact(raw["pred"])
    old = word_literal.decide(raw, auxiliary, gap)
    needed = triggers(raw, auxiliary)
    if needed["word_match"] != (gap is not None):
        raise ValueError("Incorrect selective reading")
    accept = gap is not None and not gap["truncated"] and compact(gap["pred"]) == auxiliary
    safe = auxiliary if accept and needed["letter_match"] else current
    broad = auxiliary if accept and needed["word_match"] else current
    if needed["gap_once"] and (old != safe or safe != broad):
        raise ValueError("Unexpected change in one-edit decisions")
    return dict(
        raw=current, pp6=auxiliary, gap_once=old, letter_match=safe, word_match=broad,
        literal_gap=word_literal.literal(old),
        literal_match=word_literal.literal(safe),
        letter_no_gap=auxiliary if needed["letter_match"] else current,
    )


@torch.inference_mode()
def observe(context, image, reader, *, limit=48):
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    auxiliary = compact(reader.read(image)[0])
    gap = None
    if triggers(raw, auxiliary)["word_match"]:
        gap = word_literal.read_gap(context, image, limit=limit)
    return dict(raw=raw, auxiliary=auxiliary, gap=gap)


@torch.inference_mode()
def transcribe(context, image, reader, *, limit=48):
    """Read a single word. No page metadata or reference candidates are exposed."""
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    current = compact(raw["pred"])
    auxiliary = compact(reader.read(image)[0])
    if not triggers(raw, auxiliary)["letter_match"]:
        return current
    gap = word_literal.read_gap(context, image, limit=limit)
    return decisions(raw, auxiliary, gap)["letter_match"]
