"""Check an accepted substitution by reordering the surrounding handwriting."""

from __future__ import annotations

import math

from PIL import Image

from ..adapters.ctc import path_log_probs
from . import ctc_stability
from .line_evidence import align_frames
from .word_views import ink_and_background, slot

VIEWS = ("same", "near", "far")
RULES = (*VIEWS, "positive")


def changes(parent, result):
    """Keep only independent one-Han substitutions in a recoverable lattice."""
    base = parent["pred"]
    final = result["pred"]
    paths = ctc_stability.candidates(base, result, final)
    if not paths or parent["at_limit"]:
        return None, {}
    start = result.get("compacted", base)
    selected = {}
    for bit, (a, b, i, j) in enumerate(result["regions"]):
        if not result["selected"] & (1 << bit) or b != a + 1 or j != i + 1:
            continue
        old, new = start[a], result["line_read"][i]
        if old != new and all("\u4e00" <= ch <= "\u9fff" for ch in (old, new)):
            selected[bit] = (i, old)
    return paths, selected


def intervals(size, index, protect):
    """Rotate each long flank at its middle. Never move the target column."""
    if not 0 <= index < size or protect not in (0, 1):
        raise ValueError("Invalid context or index")
    left = index - protect if index >= 4 else 0
    right = index + 1 + protect if size - index - 1 >= 4 else size
    pieces = [(left, right)]
    if left:
        pieces = [(left // 2, left), (0, left // 2), *pieces]
    if right < size:
        mid = (right + size) // 2
        pieces.extend([(mid, size), (right, mid)])
    return pieces


def prepare(image, centers, text, index):
    """The two permutations use the same seams whenever the character cut is shared."""
    width, height = image.size
    if len(text) != len(centers) or not 0 <= index < len(text):
        raise ValueError("Incompatible alignment")
    if width < 2 or min(centers) < 0 or max(centers) > 1:
        return
    if any(a >= b for a, b in zip(centers, centers[1:])):
        return
    plans = [intervals(len(text), index, p) for p in (0, 1)]
    if len(plans[0]) == 1:
        return
    ink, _ = ink_and_background(image)
    cuts = {0: 0, len(text): width}
    indices = {k for spans in plans for span in spans for k in span}
    for k in indices - cuts.keys():
        a, b = centers[k - 1] * width, centers[k] * width
        pivot = slot(ink, (a + b) / 2, min(0.18 * width / len(text), (b - a) / 3))
        if not a < pivot < b:
            return
        cuts[k] = pivot
    batch = [(image, text)]
    for spans in plans:
        moved = Image.new(image.mode, image.size)
        pos = 0
        for a, b in spans:
            if a <= index < b and pos != cuts[a]:
                raise ValueError("Displaced target ink")
            moved.paste(image.crop((cuts[a], 0, cuts[b], height)), (pos, 0))
            pos += cuts[b] - cuts[a]
        if pos != width:
            raise ValueError("Incomplete input")
        batch.append((moved, "".join(text[a:b] for a, b in spans)))
    return batch


def observe(reader, image, text, edits):
    """Repeat the base read, then score matched full CTC paths in all three views."""
    reading, prob = reader.read(image)
    if reading != text:
        return dict(reason="drift", scores={})
    processor = reader.processor
    width = processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, width / processor.pad_size["width"]))
    if len(centers) != len(text):
        return dict(reason="alignment", scores={})
    scores = {}
    for bit, (index, old) in edits.items():
        views = prepare(image, centers, text, index)
        if not views:
            scores[str(bit)] = dict(reason="cuts")
            continue
        values = {}
        bands = reader.read_bands([im for im, _ in views])
        for name, (_, after), (_, distribution) in zip(VIEWS, views, bands, strict=True):
            before = after[:index] + old + after[index + 1:]
            pair = path_log_probs(distribution, reader.alphabet, [before, after])
            if None not in pair.values():
                values[name] = pair[after] - pair[before]
        scores[str(bit)] = values if len(values) == len(VIEWS) else dict(reason="path")
    return dict(scores=scores)


def thresholds(record, bit, evidence, margin):
    """Apply the same cap to each original comparison, retaining its VLM context."""
    if not math.isfinite(margin) or not all(math.isfinite(evidence[k]) for k in VIEWS):
        raise ValueError("Non-finite context comparison")
    edges = [e for e in record["cover_edges"] if e["position"] == bit]
    n = 1 << len(record["regions"])
    expected = {a for a in range(n) if not a & (1 << bit)}
    if len(edges) != len(expected) or {e["a"] for e in edges} != expected:
        raise ValueError("Missing comparison contexts")
    scores = {"original": math.inf, **dict.fromkeys(VIEWS, math.inf)}
    for e in edges:
        lm, ctc = e.get("sum", e["full"]), e["ctc"]
        if e["b"] != e["a"] | (1 << bit) or not math.isfinite(lm + ctc) or lm + ctc <= margin:
            raise ValueError("Inconsistent accepted edge")
        scores["original"] = min(scores["original"], lm + ctc - margin)
        for k in VIEWS:
            scores[k] = min(scores[k], lm + min(ctc, evidence[k]) - margin)
    scores["positive"] = evidence["near"]
    return scores


def review(reader, image, parent, result, margin):
    """One-image 'near' veto. The image must be the one fed to both readers."""
    paths, edits = changes(parent, result)
    if not edits:
        return result["pred"]
    evidence = observe(reader, image, result["line_read"], edits)
    blocked = [
        int(k) for k, row in evidence["scores"].items()
        if "reason" not in row and thresholds(result, int(k), row, margin)["near"] <= 0
    ]
    return ctc_stability.revert(paths, result, blocked)
