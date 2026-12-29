"""Recheck disputed text in matched real, displaced, blank and rendered windows."""

from __future__ import annotations

from functools import lru_cache
import math

from PIL import Image, ImageDraw, ImageFont
import torch

from . import line_proposals
from .glyph_calibration import one_han
from .local_agreement import Trial, choices
from .word_check import path_scores
from .word_views import ink_and_background, slot


@lru_cache(maxsize=96)
def _font(path, size):
    return ImageFont.truetype(str(path), size)


def printed(text, size, paper, font):
    """Draw the comparison text on a background matching this image."""
    w, h = size
    tile = Image.new("RGB", size, paper)
    draw = ImageDraw.Draw(tile)
    point = min(72, max(12, int(min(0.68 * h, 0.80 * w / (0.92 * len(text))))))
    face = _font(font, point)
    a, b, c, d = draw.textbbox((0, 0), text, font=face)
    if c - a > w * 0.90 and point > 12:
        point = max(12, int(point * (0.86 * w) / (c - a)))
        face = _font(font, point)
        a, b, c, d = draw.textbbox((0, 0), text, font=face)
    at = ((w - max(c - a, 1)) // 2 - a, (h - max(d - b, 1)) // 2 - b)
    draw.text(at, text, font=face, fill=tuple(max(10, int(x * 0.12)) for x in paper))
    return tile


def fragments(base, proposal):
    i, j, k, end = proposal["span"]
    alt = proposal["pred"]
    if i == j or k == end:
        return base[max(0, i - 1):j + 1], alt[max(0, k - 1):end + 1]
    return base[i:j], alt[k:end]


def geometry(image, ink, x, length, span):
    """Locate the old comparison window before deciding whether any evidence is useful."""
    w, h = image.size
    if not 0 <= x <= 1 or min(length, span, h, w) <= 0:
        raise ValueError("Invalid window")
    width = max(0.58 * h, min(1.35 * h, w / length))
    extent = max(28.0, min(0.48 * w, width * (span + 0.45)))
    a = min(max(0.0, w * x - extent / 2), max(0.0, w - extent))
    b = min(w, a + extent)
    radius = max(3.0, 0.28 * width)
    start = 0 if a <= 4 else slot(ink, a, min(radius, a - 1))
    stop = w if b >= w - 4 else slot(ink, b, min(radius, w - b - 1))
    if stop - start < max(20, int(0.65 * extent)) or stop - start > int(1.65 * extent):
        start, stop = round(a), round(b)
    if stop <= start:
        stop = min(w, start + 28)
    return start, stop, width


def panels(image, bounds, center, pair, paper, font):
    a, b, unit = bounds
    w, h = image.size
    length = b - a
    size = (max(28, length), max(28, h))
    blank = Image.new("RGB", size, paper)

    def extract(x):
        left = max(0, min(x, w - length))
        out = blank.copy()
        out.paste(image.crop((left, 0, left + length, h)), ((size[0] - length) // 2, (size[1] - h) // 2))
        return out

    shift = max(12, round(0.75 * unit))
    far = round((0.82 if center < 0.5 else 0.18) * w - size[0] / 2)
    if abs(far - a) < 1.1 * size[0]:
        far = max(0, w - size[0]) if a < w / 2 else 0
    real = (a, far, max(0, a - shift), min(max(0, w - size[0]), a + shift))
    return [*(extract(x) for x in real), blank, *(printed(t, size, paper, font) for t in pair)]


def neighbors(image, ink, paper, x, width, base, other):
    """At fixed crop size, include exactly one intended adjacent slot and erase only the target."""
    i = one_han(base, other)
    if i is None:
        return {}
    w, h = image.size
    center = w * x
    radius = 0.28 * width

    def cut(offset):
        pos = center + offset * width
        if pos <= 0 or pos >= w:
            return round(pos)
        return slot(ink, pos, radius)

    a, b = cut(-0.5), cut(0.5)
    if a >= b:
        return {}
    size = max(28, round(2 * width)), max(28, h)
    out = {}
    for name, idx, origin in (("left", i - 1, b - size[0]), ("right", i, a)):
        if not 0 <= idx < len(base) - 1:
            continue
        view = Image.new("RGB", size, paper)
        view.paste(image, (-origin, (size[1] - h) // 2))
        absent = view.copy()
        absent.paste(paper, (max(0, a - origin), 0, min(size[0], b - origin), size[1]))
        out[name] = (view, absent), (base[idx:idx + 2], other[idx:idx + 2])
    return out


def encode(ctx, pair):
    paths = [ctx.encode(s) for s in pair]
    if any(
        not ids or ctx.tok.decode(ids, skip_special_tokens=True) != s
        for s, ids in zip(pair, paths, strict=True)
    ):
        return None
    return paths


def scores(ctx, views, paths):
    batch = ctx.prepare(list(views), "text")
    for key in ("image_grid_thw", "input_ids"):
        values = batch[key]
        if not torch.equal(values, values[:1].expand_as(values)):
            raise ValueError("Different prompt or resolution")
    old, new = path_scores(ctx, ctx.visual(batch), paths)
    a, b = old.sum(-1), new.sum(-1)
    if len(a) != len(views) or not torch.isfinite(torch.stack([a, b])).all():
        raise ValueError("Nonfinite local scores")
    return dict(gaps=(b - a).tolist(), before=float(a[0]), after=float(b[0]))


def observation(ctx, image, proposal, base, font, ink, paper):
    pair = fragments(base, proposal)
    paths = encode(ctx, pair)
    if not paths:
        return dict(skipped="encoding")
    seen, local = {}, {}
    cursor = proposal["locations"]["cursor"]["x"]
    unit = geometry(image, ink, cursor, len(base), max(map(len, pair)))[2]
    for name, point in proposal["locations"].items():
        x = point["x"]
        bounds = geometry(image, ink, x, len(base), max(map(len, pair)))
        key = (bounds, x < 0.5)
        if key not in seen:
            views = panels(image, bounds, x, pair, paper, font)
            seen[key] = dict(box=bounds[:2], **scores(ctx, views, paths))
        local[name] = seen[key]
    adjacent = neighbors(image, ink, paper, cursor, unit, base, proposal["pred"])
    evidence = {}
    for name, (views, words) in adjacent.items():
        labels = encode(ctx, words)
        if labels:
            evidence[name] = scores(ctx, views, labels)["gaps"]
    return dict(local=local, adjacent=evidence, required=len(adjacent))


@torch.inference_mode()
def observe(ctx, index, image, base, ids, truncated, font):
    result = line_proposals.propose(ctx, index, image, base, ids, truncated)
    if result["proposals"]:
        ink, paper = ink_and_background(image)
        for proposal in result["proposals"]:
            proposal.update(observation(ctx, image, proposal, base, font, ink, paper))
    return result


def trial(proposal, name):
    g, remote, left, right, blank, a, b = proposal["local"][name]["gaps"]
    return Trial(
        proposal["pred"], proposal["margin"], proposal["full"], proposal["cover"],
        g, remote, blank, g - max(left, right), a, b,
    )


def validate(proposal):
    values = list(proposal["adjacent"].values())
    if any(not math.isfinite(x) for pair in values for x in pair):
        raise ValueError("Nonfinite side evidence")
    positive = [g > 0 for g, _ in values]
    drops = [g - erased > math.log(4) for g, erased in values]
    agrees = [a and b for a, b in zip(positive, drops, strict=True)]
    local = proposal["local"]["cursor"]
    return dict(
        one_side=any(agrees),
        both_sides=bool(agrees) and len(agrees) == proposal["required"] and all(agrees),
        side_direction=any(positive),
        side_erased=any(drops),
        near_positive=local["gaps"][0] > math.log(4),
        absolute=local["after"] >= math.log(0.5),
    )


GUARDS = ("one_side", "both_sides", "side_direction", "side_erased", "near_positive", "absolute")


def select(base, observation, *, legacy):
    """Always validate the same winner. Never re-rank by the side check."""
    group = [item for item in observation["proposals"] if "skipped" not in item]
    systems = {}
    for name in ("uniform", "cursor", *(("fixed",) if legacy else ())):
        selected = choices(base, [trial(item, name) for item in group])
        if name == "cursor":
            systems.update(selected)
        else:
            for method in ("strict", "no_render"):
                systems[name + "_" + method] = selected[method]
    winner = next((item for item in group if item["pred"] == systems["strict"]), None)
    if winner:
        verified = validate(winner)
        systems.update({k: systems["strict"] if verified[k] else base for k in GUARDS})
    else:
        systems.update(dict.fromkeys(GUARDS, base))
    return systems
