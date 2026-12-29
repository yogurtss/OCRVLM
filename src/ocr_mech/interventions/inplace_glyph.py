"""Interrogate the same native decoding step while changing only one image slot."""

from __future__ import annotations

import math

from PIL import Image, ImageOps
import torch

from .glyph_calibration import MARGIN, renders, rules
from .word_check import letter_box


METHODS = (
    "second", "local", "calibrated", "calibrated_shift",
    "midpoint", "erased", "located_midpoint", "opposing", "inplace", "inplace_and_local",
    "inplace_path", "path", "path_erased", "path_located", "path_both",
)


def draw(image, box, background, pair):
    """Use the same ink, scale, support and rendered glyphs at both locations."""
    w, h = image.size
    a, top, b, bottom = box
    d = b - a
    if not (0 <= a < b <= w and top == 0 and bottom == h and d >= 2 and len(pair) == 2):
        raise ValueError("Invalid replacement")
    x = w - d if a + b <= w else 0
    if max(a, x) < min(b, x + d):
        return None
    size = min(d, h)
    color = (0, 0, 0) if sum(background) > 3 * 127 else (255, 255, 255)

    def replacement(left, glyph=None):
        out = image.convert("RGB").copy()
        out.paste(background, (left, 0, left + d, h))
        if glyph is not None:
            mask = ImageOps.invert(glyph.convert("L")).resize((size, size), Image.Resampling.LANCZOS)
            box = left + (d - size) // 2, (h - size) // 2
            out.paste(Image.new("RGB", mask.size, color), box, mask)
        return out

    return [
        image.convert("RGB"), replacement(a),
        *(replacement(pos, glyph) for pos in (a, x) for glyph in pair)
    ]


def branches(ids, competition):
    j = competition["step"]
    if not 0 <= j < len(ids) or ids[j] != competition["first"]:
        raise ValueError("Invalid branch step")
    history = ids[:j]
    suffix = ids[j + 1:j + 4]
    if len(suffix) < 3:
        suffix = [*suffix, None]
    paths = [
        [*history, competition[name], *suffix[:-1]] for name in ("first", "second")
    ]
    return paths, suffix


def score(ctx, images, paths, suffix):
    """Direct gap at identical history, then the gap including the shared continuation."""
    batch = ctx.prepare(images, "text")
    for name in ("input_ids", "image_grid_thw"):
        v = batch[name]
        if not torch.equal(v, v[:1].expand_as(v)):
            raise ValueError("Prompt or grid changed")
    visual = ctx.visual(batch)
    positions = visual[1]
    if not torch.equal(positions, positions[:, :1].expand_as(positions)):
        raise ValueError("Position IDs changed")
    inputs = ctx.extend(visual, paths)
    state = ctx.lm(**inputs, use_cache=False).last_hidden_state[:, -1 - len(suffix):]
    j = len(paths[0]) - len(suffix)
    a, b = paths[0][j], paths[1][j]
    current = ctx.head(state[:, 0]).float()
    x, y = current.chunk(2, dim=0)
    drift = (x - y).abs().max()
    gap = x[:, b] - x[:, a]
    after = torch.zeros(len(state), device=gap.device, dtype=gap.dtype)
    for i, label in enumerate(suffix, start=1):
        dist = ctx.head(state[:, i]).float().log_softmax(-1)
        if label is None:
            after += dist[:, sorted(ctx.eos)].logsumexp(-1)
        else:
            after += dist[:, label]
    old, new = after.chunk(2)
    gains = gap + (new - old)
    out = torch.stack((gap, gains), dim=0)
    if not torch.isfinite(out).all() or not torch.isfinite(drift):
        raise ValueError("Nonfinite next-token likelihood")
    return out.tolist(), float(drift)


@torch.inference_mode()
def observe(ctx, font, image, text, ids, trial):
    i = trial["index"]
    alt = trial["other"]
    changed = list(ids)
    changed[trial["step"]] = trial["second"]
    if ctx.tok.decode(changed, skip_special_tokens=True) != text[:i] + alt + text[i + 1:]:
        raise ValueError("Candidate ID does not represent the same substitution")
    box, background = letter_box(image, len(text), i)
    if list(box) != trial["box"]:
        raise ValueError("Different character footprint")
    pair = renders(font, text[i], alt)
    if pair is None:
        raise ValueError("Cannot redraw the same letter")
    views = draw(image, box, background, pair)
    if views is None:
        return dict(skipped="overlap")
    paths, suffix = branches(ids, trial)
    (s, f), drift = score(ctx, views, paths, suffix)
    return dict(
        step=s, path=f, common=drift, drift=abs(s[0] + trial["gap"]),
        count=len(suffix), eos=suffix[-1] is None,
    )


def evidence(views):
    if len(views) != 6 or not all(map(math.isfinite, views)):
        raise ValueError("Expected six comparable views")
    original, erase, a, b, left, right = views
    effect = b - a
    remote = right - left
    midpoint = original - (a + b) / 2
    centered = midpoint > MARGIN
    located = effect > 2 * MARGIN and effect > 2 * abs(remote)
    erased = original - erase > MARGIN
    return dict(
        correct_order=effect > 0, opposing=a < 0 < b, located=located,
        midpoint=centered, erased=erased, reliable=located and centered and erased,
        direct=original > MARGIN, missing=erase > MARGIN,
    )


def decisions(proposal, obs):
    selected = {k: False for k in METHODS}
    if "skipped" in proposal:
        if obs is not None:
            raise ValueError("Unexpected observation on an omitted position")
        return selected
    local = rules(proposal)
    selected.update({k: local[k] for k in ("second", "local", "calibrated", "calibrated_shift")})
    if not obs:
        raise ValueError("Missing observation")
    if "skipped" in obs:
        return selected
    now, path = evidence(obs["step"]), evidence(obs["path"])
    selected.update(
        midpoint=now["midpoint"],
        erased=now["erased"],
        located_midpoint=now["located"] and now["midpoint"],
        opposing=now["opposing"] and now["midpoint"],
        inplace=now["reliable"],
        inplace_and_local=now["reliable"] and local["calibrated_shift"],
        inplace_path=path["reliable"],
        path=path["direct"], path_erased=path["direct"] and path["erased"],
        path_located=path["direct"] and now["located"],
        path_both=path["direct"] and path["erased"] and now["located"] and path["located"],
    )
    return selected


def choose(text, trials, observations):
    result = {k: list(text) for k in METHODS}
    used = set()
    for t, obs in zip(trials, observations, strict=True):
        i = t["index"]
        if i in used or not 0 <= i < len(text) or len(t["other"]) != 1 or text[i] == t["other"]:
            raise ValueError("Invalid character location")
        used.add(i)
        for k, change in decisions(t, obs).items():
            if change:
                result[k][i] = t["other"]
    return {k: "".join(chars) for k, chars in result.items()}
