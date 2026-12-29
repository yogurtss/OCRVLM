"""Local evidence for aligned disagreements between two frozen line readings."""

from __future__ import annotations

import math

from PIL import Image
import torch

from ..adapters.ctc import path_log_probs
from .line_evidence import align_frames
from .word_check import occlusions, path_scores
from .word_views import ink_and_background, slot


def disputes(base, reading):
    """Only one-to-one CJK substitutions, with no edits to layout or punctuation."""
    if not (5 <= len(base) == len(reading) <= 64) or "\n" in base or "�" in base + reading:
        return []
    diff = [j for j, (a, b) in enumerate(zip(base, reading, strict=True)) if a != b]
    if len(diff) > 3:
        return []
    return [j for j in diff if all("\u4e00" <= c <= "\u9fff" for c in (base[j], reading[j]))]


def glyph_views(image, centers, i):
    """Use estimated CTC centers only to locate the patch. Never access a text box."""
    if not 0 <= i < len(centers) or any(not 0 <= x <= 1 for x in centers):
        raise ValueError("Invalid glyph location")
    if any(a >= b for a, b in zip(centers, centers[1:])):
        return
    w, h = image.size
    step = w / len(centers)
    ink, bg = ink_and_background(image)
    cuts = []
    for k in (i - 1, i):
        if k < 0 or k + 1 == len(centers):
            cuts.append(0 if k < 0 else w)
            continue
        a, b = centers[k] * w, centers[k + 1] * w
        pos = slot(ink, (a + b) / 2, min(0.18 * step, 0.33 * (b - a)))
        if not a < pos < b:
            return
        cuts.append(pos)
    left, right = cuts
    if not 0.45 * step <= right - left <= 1.8 * step:
        return
    box = (left, 0, right, h)
    panels = occlusions(image, box, bg)
    if not panels:
        return
    only = Image.new("RGB", image.size, bg)
    only.paste(panels[0].crop(box), (left, 0))
    return panels + [only], box


def _encode(ctx, texts):
    paths = [ctx.encode(t) for t in texts]
    for ids, text in zip(paths, texts, strict=True):
        if not ids or len(ids) > 80 or ctx.tok.decode(ids, skip_special_tokens=True) != text:
            return
    return paths


def _compare(ctx, visual, paths):
    a, b = path_scores(ctx, visual, paths)
    j = next((i for i, (x, y) in enumerate(zip(*paths)) if x != y), min(map(len, paths)))
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Invalid likelihood")
    return dict(
        full=(b[:, j:].sum(-1) - a[:, j:].sum(-1)).tolist(),
        first=(b[:, j] - a[:, j]).tolist(),
        drift=float((a[:, :j] - b[:, :j]).abs().max()) if j else 0.0,
        shared=j,
    )


@torch.inference_mode()
def probe(ctx, ctc, image, base, other):
    """Factorial local and surrounding ink. A second query scores the isolated characters."""
    indices = disputes(base, other)
    if not indices:
        return dict(reason="ineligible", probes=[])
    text, prob = ctc.read(image)
    if text != other:
        return dict(reason="ctc_drift", probes=[])
    width = ctc.processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, width / ctc.processor.pad_size["width"]))
    if len(centers) != len(text):
        return dict(reason="unaligned", probes=[])
    options = [base[:j] + other[j] + base[j + 1 :] for j in indices]
    ctc_scores = path_log_probs(prob, ctc.alphabet, [base, *options])
    trials = []
    for i, alt in zip(indices, options, strict=True):
        panels = glyph_views(image, centers, i)
        line = _encode(ctx, [base, alt])
        glyph = _encode(ctx, [base[i], other[i]])
        if not panels or not line or not glyph or None in (ctc_scores[base], ctc_scores[alt]):
            continue
        views, rect = panels
        batch = ctx.prepare(views, "text")
        grid = batch["image_grid_thw"]
        if not torch.equal(grid, grid[:1].expand_as(grid)):
            raise ValueError("Mask changed model resolution")
        visual = ctx.visual(batch)
        trials.append(
            dict(
                index=i,
                column=list(rect),
                ctc=ctc_scores[alt] - ctc_scores[base],
                line=_compare(ctx, visual, line),
                glyph=_compare(ctx, visual, glyph),
            )
        )
    return dict(reason="tested" if trials else "unavailable", probes=trials)


def rules(trial, margin=math.log(4)):
    original, hidden, remote, blank, only = trial["line"]["full"]
    _, _, _, empty, glyph = trial["glyph"]["full"]
    ctc = trial["ctc"]
    if not all(
        math.isfinite(x) for x in (original, hidden, remote, blank, only, empty, glyph, ctc)
    ):
        raise ValueError("Nonfinite dispute scores")
    local = original - hidden
    localized = local > margin and remote > hidden
    support = ctc > margin
    return dict(
        ctc_only_change=support,
        vlm_only_change=original > margin,
        ordinary_sum=original + ctc > margin,
        subtract_blank=support and original - blank > margin,
        localized=support and localized,
        isolated=support and glyph > margin,
        isolated_shift=support and glyph - empty > margin,
        joint=support and localized and glyph > margin,
        joint_shift=support and localized and glyph - empty > margin,
        remote=support and original - remote > margin and glyph > margin,
        fixed_sequence=support and localized and only - blank > margin,
    )
