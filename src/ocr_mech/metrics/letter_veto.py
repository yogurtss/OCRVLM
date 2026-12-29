"""Allow additional font-dependent corrections only if the visible old letter lacks witnesses."""

from __future__ import annotations

from collections import defaultdict
import re

import numpy as np

from . import glyph_neighbors as glyphs, letter_templates as templates


MAIN = "veto"
METHODS = (MAIN, "unchecked", "word_only", "old_only", "one", "free_width", "pooled", "masked")


def additions(source, fixed, automatic):
    """Lock every word already touched by the fixed check. Require one change in the new word."""
    if fixed["source"] != source or automatic["source"] != source:
        raise ValueError("Different initial texts")
    baseline, alternative = fixed["pred"], automatic["pred"]
    if not len(source) == len(baseline) == len(alternative):
        raise ValueError("Unexpected length change")
    proposals = {e["index"]: e for e in automatic["geometry_edits"] + automatic["edits"]}
    if set(proposals) != {i for i, (a, b) in enumerate(zip(source, alternative, strict=True)) if a != b}:
        raise ValueError("Unreported additional edit")
    selected = []
    for token in re.finditer(r"\S+", source):
        if baseline[token.start():token.end()] != token[0]:
            continue
        touched = [i for i in range(token.start(), token.end()) if i in proposals]
        if len(touched) == 1:
            i, = touched
            e = proposals[i]
            if e["old"] != source[i] or e["new"] != alternative[i]:
                raise ValueError("Inconsistent proposed substitution")
            selected.append({k: e[k] for k in ("index", "old", "new", "box")})
    return selected


def support(points, scores, index):
    """One vote per spelling. Exclude every copy of the queried word, ignoring case."""
    if len(points) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Mismatched visual evidence")
    own = points[index]
    others = defaultdict(list)
    alternative = -1.
    for p, value in zip(points, scores, strict=True):
        if p.word == own.word:
            continue
        if p.symbol == own.symbol:
            others[p.word].append((float(value), p.index))
        else:
            alternative = max(float(value), alternative)
    strongest = sorted((max(x) for x in others.values()), reverse=True)
    votes = [j for score, j in strongest if score > max(.98, alternative)]
    return dict(witnesses=votes, rivals=alternative, top=[value for value, _ in strongest[:2]])


def observe(image, source, proposals, engine):
    """Reevaluate geometry and template changes together using whole-word ink and same-page witnesses."""
    if not proposals:
        return []
    pixels = np.asarray(image.convert("RGB"))
    bank = engine.templates
    points, em = glyphs.sites(pixels, source, bank.advances)
    if not 10 <= len(points) <= 1024:
        raise ValueError("Incompatible original placement")
    _, _, size = templates.align(templates.sample(pixels, points, em), bank.templates,
                                 [templates.ABC.index(p.symbol) for p in points])
    sim = glyphs.similarities(pixels, points, em)
    locations = {p.index: i for i, p in enumerate(points)}
    options = dict(type_only=dict(edits=[dict(e, size=size) for e in proposals]), templates=dict(edits=[]))
    updates = engine.engine.observe(image, source, source, options)
    for e in updates:
        j = locations[e["index"]]
        e.update(support(points, sim[j], j))
        e.pop("peer")
    return updates


def accept(observation, method):
    if method not in METHODS:
        raise ValueError("Unknown veto condition")
    if method == "unchecked":
        return True
    if method != "word_only" and len(observation["witnesses"]) >= (1 if method == "one" else 2):
        return False
    if method == "old_only":
        return True
    q = observation["word"]
    return q["best"] >= .90 and q["gain" if method == "free_width" else "width_gain"] > 0
