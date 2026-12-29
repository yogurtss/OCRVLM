"""Retest a proposed letter with matched and displaced text boundaries."""

from __future__ import annotations

import math

from PIL import Image
import torch

from ..data.word_cuts import positions
from ..tracing.word_cuts import encode
from .word_check import letter_box, occlusions, path_scores
from .word_repair import same_case
from .word_views import compact, one_edit


STYLES = ("aligned", "displaced", "literal", "space", "outer")
MARGIN = math.log(4)


def proposal(reads):
    a, b = (reads[k] for k in ("raw", "gap"))
    old, new = compact(a["pred"]), compact(b["pred"])
    if a["truncated"] or b["truncated"] or not 5 <= len(old) <= 32:
        return None
    if not old.isalpha() or not old.isascii() or not same_case(old, new):
        return None
    return old, new


def insert_panel(im, x, gap, color):
    """Insert a strip before column x without translating columns on its left."""
    w, h = im.size
    if gap <= 0 or not 0 <= x <= w:
        raise ValueError("Invalid boundary")
    out = Image.new("RGB", (w + gap, h), color)
    if x:
        out.paste(im.crop((0, 0, x, h)), (0, 0))
    if x < w:
        out.paste(im.crop((x, 0, w, h)), (x + gap, 0))
    return out


def panels(image, n, index):
    """Three placements for each of the original, target-erased and far-erased views."""
    w, h = image.size
    if w < 2 or h < 2:
        return None
    box, color = letter_box(image, n, index)
    a, _, b, _ = box
    if b - a < 2 or not 0.45 <= (b - a) * n / w <= 1.8:
        return None
    masked = occlusions(image, box, color)
    if masked is None:
        return None
    near, far = positions(n, index)
    x = letter_box(image, n, far)[0][0]
    gap = max(3, round(h * 0.8))
    if near <= index:
        if not 0 < x < a:
            return None
        columns = [a, x, 0]
        fixed = a + gap, 0, b + gap, h
    else:
        if not b < x < w:
            return None
        columns = [b, x, w]
        fixed = box
    views = []
    for source in masked[:3]:
        for cut in columns:
            im = insert_panel(source, cut, gap, color)
            if im.crop(fixed).tobytes() != source.crop(box).tobytes():
                raise ValueError("Displaced disputed glyph")
            views.append(im)
    return views, dict(cuts=[near, far], columns=columns, box=list(box), gap=gap)


@torch.inference_mode()
def observe(ctx, image, words):
    i = one_edit(*words)
    if i is None:
        raise ValueError("Need a single letter disagreement")
    result = panels(image, len(words[0]), i)
    if result is None:
        return dict(skipped="box")
    views, details = result
    codes = [encode(ctx, word, details["cuts"]) for word in words]
    batch = ctx.prepare(views, "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Different word grids")
    visual = ctx.visual(batch)
    scores = {}
    for name in codes[0]:
        a, b = path_scores(ctx, visual, [c[name] for c in codes])
        diff = b.sum(-1) - a.sum(-1)
        if diff.shape != (9,) or not torch.isfinite(diff).all():
            raise ValueError("Invalid path comparison")
        scores[name] = diff.reshape(3, 3).tolist()
    return dict(details=details, paths=codes, scores=scores)


def contrasts(scores):
    """Rows are original/target/far. Columns are near cut/far cut/outer padding."""
    for key in ("literal", "cut0", "cut1", "space0", "space1"):
        if len(scores[key]) != 3 or any(
            len(row) != 3 or not all(math.isfinite(x) for x in row) for row in scores[key]
        ):
            raise ValueError("Invalid score matrix")
    for name, left, right in (
        ("aligned", "cut0", "cut1"),
        ("displaced", "cut1", "cut0"),
        ("literal", "literal", "literal"),
        ("space", "space0", "space1"),
        ("outer", "literal", "literal"),
    ):
        i, j = (2, 2) if name == "outer" else (0, 1)
        first, second = scores[left], scores[right]
        x, y = first[0][i], second[0][j]
        near = (first[1][i] + second[1][j]) / 2
        far = (first[2][i] + second[2][j]) / 2
        raw = (x + y) / 2
        yield name, dict(minimum=min(x, y), direct=raw, target=raw - near, remote=far - near)


def decide(reads, result):
    pair = proposal(reads)
    old = compact(reads["raw"]["pred"])
    changed = pair[1] if pair else old
    rules = dict(propose=changed, located=old)
    for name in STYLES:
        for test in ("both", "odds", "local"):
            rules[f"{name}_{test}"] = old
    if bool(pair) != (result is not None):
        raise ValueError("Mismatch between proposals and scores")
    if not pair or "skipped" in result:
        return rules
    rules["located"] = changed
    for name, values in contrasts(result["scores"]):
        both = values["minimum"] > 0
        if both:
            rules[name + "_both"] = changed
        if values["direct"] > MARGIN:
            rules[name + "_odds"] = changed
        if both and min(values["target"], values["remote"]) > MARGIN:
            rules[name + "_local"] = changed
    return rules
