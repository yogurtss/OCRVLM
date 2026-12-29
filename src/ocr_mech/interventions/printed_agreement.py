"""Re-read only those printed words that can change the original transcript."""

from __future__ import annotations

from collections import defaultdict
import string

import torch

from .printed_words import locate_words, read_crop
from .word_consensus import context, index, locate, revise


def localize(text, regions):
    """Keep duplicates until all matching crops have been checked."""
    candidates = index(text)
    readings = " ".join(line["text"] for line in regions)
    offset = 0
    claims = defaultdict(list)
    for line in regions:
        for w in line["words"]:
            start, end = w["span"]
            neighbors = context(readings, offset + start, offset + end)
            m = locate(neighbors, candidates, w["line"])
            if m is not None:
                claims[m.start()].append((w, m))
        offset += len(line["text"]) + 1
    return [matches for matches in claims.values() if any(w["line"] != m[0] for w, m in matches)]


@torch.inference_mode()
def agree(context_model, reader, image, base, limit):
    """Replace one ASCII letter per verified word. Abstain on repeated claimants or a budget hit."""
    text = base["pred"]
    info = dict(triggers=0, regions=0, checked=0, edits=[])
    fallback = text, base["n_tokens"], info
    if base["at_limit"] or not index(text):
        return fallback
    rows = list(locate_words(reader, image))
    info["regions"] = len(rows)
    edits = []
    for matches in localize(text, rows):
        supported = []
        for word, m in matches:
            info["checked"] += 1
            reads = read_crop(reader, word["crop"], audit=False)
            if word["line"] in {v.strip(string.punctuation) for v in reads.values()}:
                supported.append(
                    dict(start=m.start(), end=m.end(), old=m[0], new=word["line"], box=word["box"])
                )
        if len(supported) == 1 and supported[0]["old"] != supported[0]["new"]:
            edits.extend(supported)
    if not edits:
        return fallback
    revised = revise(text, edits)
    ids = context_model.encode(revised)
    if (
        not ids
        or len(ids) >= limit
        or context_model.tok.decode(ids, skip_special_tokens=True) != revised
    ):
        info["reason"] = "budget_or_encoding"
        return fallback
    return revised, len(ids), dict(info, triggers=len(edits), edits=edits)
