"""Compare a native runner-up with a tight crop and two rendered character controls."""

from __future__ import annotations

import math

from PIL import Image
import torch

from ..data.render import glyph
from .word_check import letter_box, path_scores


UNCERTAINTY = math.log(16)
MARGIN = math.log(4)
METHODS = (
    "second",
    "local",
    "empty_offset",
    "calibrated",
    "local_shift",
    "empty_shift",
    "calibrated_shift",
    "both_rendered",
    "with_history",
    "shift_only",
)


def one_han(old: str, new: str):
    """Reject length, whitespace and punctuation changes, even within a merged token."""
    if len(old) != len(new):
        return None
    differences = [i for i, (x, y) in enumerate(zip(old, new)) if x != y]
    if len(differences) != 1:
        return None
    i = differences[0]
    if not all("\u4e00" <= c <= "\u9fff" for c in (old[i], new[i])):
        return None
    return i


def competing(tok, text, ids, pairs, *, special=()):
    """The alternative is exactly the second ID, never a lower ranked valid character."""
    if len(ids) != len(pairs):
        raise ValueError("Need one top-two observation per generated token")
    options = {}
    drift = ambiguous = 0
    for j, (predicted, second, gap) in enumerate(pairs):
        if not math.isfinite(gap) or gap < 0 or second == predicted:
            raise ValueError("Invalid top-two prediction")
        if ids[j] != predicted:
            drift += 1
            continue
        if gap > UNCERTAINTY or second in special:
            continue
        ambiguous += 1
        alternative = tok.decode([*ids[:j], second, *ids[j + 1 :]], skip_special_tokens=True)
        i = one_han(text, alternative)
        if i is None:
            continue
        row = dict(step=j, index=i, gap=gap, first=predicted, second=second, other=alternative[i])
        if i not in options or gap < options[i]["gap"]:
            options[i] = row
    choices = sorted(options.values(), key=lambda r: (r["gap"], r["index"]))[:3]
    return dict(ambiguous=ambiguous, drift=drift, available=len(options), candidates=choices)


def top_two(ctx, image, ids):
    visual = ctx.visual(ctx.prepare([image], "text"))
    if len(ids) > 1:
        inputs = ctx.extend(visual, [ids[:-1]])
    else:
        emb, pos = visual
        mask = torch.ones(emb.shape[:2], device=emb.device, dtype=torch.long)
        inputs = dict(inputs_embeds=emb, position_ids=pos, attention_mask=mask)
    hidden = ctx.lm(**inputs, use_cache=False).last_hidden_state[0, -len(ids) :]
    values = []
    for chunk in hidden.split(16):
        scores, tokens = ctx.head(chunk).float().topk(2, dim=-1)
        gaps = scores[:, 0] - scores[:, 1]
        values.extend(
            (a, b, float(g)) for (a, b), g in zip(tokens.tolist(), gaps.tolist(), strict=True)
        )
    return values


def shifted_windows(image, box, background, *, side=96):
    """Keep all three window sizes identical, padding off-canvas pixels with background."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width < 2 or top or bottom != image.height or not 0 <= left < right <= image.width:
        raise ValueError("Invalid column range")
    panels = []
    for step in (0, -(width // 2), width // 2):
        rect = Image.new("RGB", (width, height), background)
        rect.paste(image, (-left - step, 0))
        tile = Image.new("RGB", (side, side), background)
        scale = (side - 8) / max(width, height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        crop = rect.resize(size, Image.Resampling.LANCZOS)
        tile.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        panels.append(tile)
    return [*panels, Image.new("RGB", (side, side), background)]


def renders(font, a, b):
    first, second = (glyph(ch, font, 96).convert("RGB") for ch in (a, b))
    missing = glyph(chr(0x10FFFF), font, 96).convert("RGB").tobytes()
    invalid = {missing, bytes([255]) * 96 * 96 * 3}
    if first.tobytes() == second.tobytes() or {first.tobytes(), second.tobytes()} & invalid:
        return None
    return [first, second]


def match(ctx, font, image, text, candidate):
    i, alt = candidate["index"], candidate["other"]
    a, b = text[i], alt
    paths = [ctx.encode(c) for c in (a, b)]
    if any(
        not ids or ctx.tok.decode(ids, skip_special_tokens=True) != ch
        for ids, ch in zip(paths, (a, b), strict=True)
    ):
        return dict(skipped="encoding")
    drawn = renders(font, a, b)
    if drawn is None:
        return dict(skipped="font")
    box, bg = letter_box(image, len(text), i)
    if box[2] - box[0] < 2 or not 0.45 <= (box[2] - box[0]) * len(text) / image.width <= 1.8:
        return dict(skipped="width")
    batch = ctx.prepare(shifted_windows(image, box, bg) + drawn, "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Different glyph grids")
    old, new = path_scores(ctx, ctx.visual(batch), paths)
    scores = new.sum(-1) - old.sum(-1)
    if scores.numel() != 6 or not torch.isfinite(scores).all():
        raise ValueError("Invalid character scores")
    return dict(box=list(box), scores=scores.tolist(), lengths=[len(s) for s in paths])


@torch.inference_mode()
def observe(ctx, font, image, text, ids, truncated):
    """Accept only OCR+image input. No labels, source tags or second recognizer."""
    if truncated or not 5 <= len(text) <= 64 or len(text.splitlines()) != 1 or "�" in text:
        return dict(skipped="line", candidates=[])
    if (
        not ids
        or any(t in ctx.eos for t in ids)
        or ctx.tok.decode(ids, skip_special_tokens=True) != text
    ):
        return dict(skipped="encoding", candidates=[])
    pairs = top_two(ctx, image, ids)
    result = competing(ctx.tok, text, ids, pairs, special=ctx.tok.all_special_ids)
    for candidate in result["candidates"]:
        candidate.update(match(ctx, font, image, text, candidate))
    return result


def rules(row):
    g, left, right, blank, first, second = row["scores"]
    if not all(math.isfinite(v) for v in (*row["scores"], row["gap"])):
        raise ValueError("Non-finite calibration")
    center = (first + second) / 2
    shifts = max(left, right)
    useful = second > first
    net = g - center
    return dict(
        second=True,
        local=g > MARGIN,
        empty_offset=g - blank > MARGIN,
        calibrated=useful and net > MARGIN,
        local_shift=g > MARGIN and shifts <= 0,
        empty_shift=g - blank > MARGIN and shifts <= blank,
        calibrated_shift=useful and net > MARGIN and shifts <= center,
        both_rendered=first < -MARGIN and second > MARGIN and net > MARGIN and shifts <= center,
        with_history=useful and net - row["gap"] > MARGIN and shifts <= center,
        shift_only=g - shifts > MARGIN,
    )


def choices(text, record):
    output = {k: list(text) for k in METHODS}
    seen = set()
    for item in record["candidates"]:
        i = item["index"]
        if i in seen or not 0 <= i < len(text) or one_han(text[i], item["other"]) is None:
            raise ValueError("Invalid or repeated candidate")
        seen.add(i)
        if "skipped" in item:
            continue
        for name, accept in rules(item).items():
            if accept:
                output[name][i] = item["other"]
    return {k: "".join(chars) for k, chars in output.items()}
