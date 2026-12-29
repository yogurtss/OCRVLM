"""Attach physical lines to unique substrings, without any reference text or boxes."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from PIL import ImageOps
from scipy.ndimage import binary_closing, binary_opening

from ..adapters.ctc import path_log_probs
from .line_evidence import anchor_scores, select
from .view_replay import well_formed_table


def bands(image, max_lines):
    """Cut only at low-ink valleys. Discard long rules for *finding* rows only."""
    gray = np.asarray(image.convert("L")).astype(np.float32)
    h, w = gray.shape
    if min(h, w) < 12:
        return []
    ink = gray < min(195, np.percentile(gray, 90) - 55)
    if ink.mean() > 0.4:
        return []
    # Suppress long straight lines in the projection. No original pixels are overwritten.
    if h > 40:
        ink &= ~binary_opening(ink, np.ones((max(25, h // 3), 1)))
    ink &= ~binary_opening(ink, np.ones((1, max(40, w // 5))))
    indices = np.flatnonzero(binary_closing(ink.sum(axis=1) >= max(2, 0.004 * w), np.ones(3)))
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    valid = [(int(a[0]), int(a[-1]) + 1) for a in groups if len(a) >= 7]
    if not valid or len(valid) > max_lines:
        return []
    median = np.median([hi - lo for lo, hi in valid])
    output = []
    for start, stop in valid:
        if not 0.6 * median <= stop - start <= 1.65 * median:
            continue
        ix = np.flatnonzero(ink[start:stop].any(0))
        if not len(ix):
            continue
        if not 3.5 <= (ix[-1] - ix[0] + 1) / (stop - start) <= 70:
            continue
        pad = max(2, round(0.16 * (stop - start)))
        rect = (
            max(0, int(ix[0]) - 1),
            max(0, start - 1),
            min(w, int(ix[-1]) + 2),
            min(h, stop + 1),
        )
        output.append((rect, ImageOps.expand(image.crop(rect), pad, "white")))
    return output


def lookup(text, task, flank):
    """Keep offsets in the raw prediction, excluding markup and cell boundaries."""
    units = (
        re.finditer(r"(?<=<fcel>)[^<]*", text) if task == "table" else [re.match(r"[\s\S]*", text)]
    )
    index = defaultdict(list)
    for unit in units:
        if "$" in unit[0] or "\\" in unit[0]:
            continue
        positions = [unit.start() + i for i, c in enumerate(unit[0]) if not c.isspace()]
        line = "".join(text[i] for i in positions)
        for i in range(flank, len(line) - flank):
            if line[i].isalnum():
                key = (line[i - flank : i], line[i + 1 : i + flank + 1])
                index[key].append(positions[i])
    return {key: values[0] for key, values in index.items() if len(values) == 1}


def matches(text, index, reading, flank):
    """Use both context anchors. A new spelling cannot change other cells or markup."""
    places = [i for i, c in enumerate(reading) if not c.isspace()]
    line = "".join(reading[j] for j in places)
    for i in range(flank, len(line) - flank):
        new = line[i]
        if not new.isalnum():
            continue
        key = (line[i - flank : i], line[i + 1 : i + flank + 1])
        if key not in index:
            continue
        offset = index[key]
        old = text[offset]
        if old == new or old.isdigit() != new.isdigit() or old.isascii() != new.isascii():
            continue
        j = places[i]
        reverted = reading[:j] + old + reading[j + 1 :]
        yield offset, text[:offset] + new + text[offset + 1 :], reverted


def read_block(
    context,
    ctc,
    image,
    base,
    task,
    limit,
    *,
    max_lines=16,
    flank=2,
    max_edits=3,
    clip=5.0,
    margin=1.38629436112,
    horizon=6,
):
    """Score only replacements supported by a uniquely aligned physical line."""
    text = base["pred"]
    stats = dict(triggers=0, edits=[], regions=0)
    fallback = (text, base["n_tokens"], stats)
    if base["at_limit"] or (task == "table" and not well_formed_table(text)):
        return fallback
    idx = lookup(text, task, flank)
    if not idx:
        return fallback
    found = bands(image, max_lines)
    stats["regions"] = len(found)
    if not found:
        return fallback
    proposals = defaultdict(list)
    outputs = ctc.read_bands([panel for _, panel in found])
    for (rect, _), (line, prob) in zip(found, outputs, strict=True):
        variants = list(matches(text, idx, line, flank))
        if not variants:
            continue
        vals = path_log_probs(prob, ctc.alphabet, [line] + [v[2] for v in variants])
        for i, candidate, reverted in variants:
            if vals[line] is None or vals[reverted] is None:
                continue
            gap = vals[line] - vals[reverted]
            proposals[i].append(dict(pos=i, pred=candidate, ctc=[gap], rect=rect))
    edits = [v[0] for v in proposals.values() if len(v) == 1 and v[0]["ctc"][0] > 0.5]
    if edits:
        edits.sort(key=lambda x: x["ctc"][0], reverse=True)
        visual = context.visual(context.prepare([image], task))
        stats["edits"] = anchor_scores(context, visual, text, edits[:max_edits], limit, horizon)
        choice = select(stats["edits"], clip, margin)
        if choice:
            return choice["pred"], choice["n_tokens"], dict(stats, triggers=1)
    return fallback
