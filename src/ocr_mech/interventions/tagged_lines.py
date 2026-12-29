"""Query printed line identifiers without giving the model any transcript text."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont
import torch

from ..tracing.free_routes import greedy, mix
from ..tracing.stop_probe import visual_rows


def tags(digits):
    if len(digits) < 2 or not set(digits) <= set("0123456789") or len(set(digits)) != len(digits):
        raise ValueError("Require distinct single-digit row labels")
    return tuple(f"[{d}]" for d in digits)


def attach(image, centers, labels, font, *, width=99, size=42):
    """Add a blank margin. Never erase or translate pixels within a line relative to each other."""
    if not centers or len(centers) != len(labels) or sorted(centers) != list(centers):
        raise ValueError("One label per ordered row center")
    if width < 1 or size < 1:
        raise ValueError("Invalid label geometry")
    face = ImageFont.truetype(str(font), size)
    canvas = Image.new("RGB", (width + image.width, image.height), "white")
    draw = ImageDraw.Draw(canvas)
    last = -1
    for y, label in zip(centers, labels, strict=True):
        if not 0 <= y < image.height:
            raise ValueError("Center outside the image")
        if label:
            pt = (round(width / 2), y)
            left, top, right, bottom = draw.textbbox(pt, label, font=face, anchor="mm")
            if left < 0 or right > width or top < 0 or top < last or bottom > image.height:
                raise ValueError("Overlapping or clipped row label")
            draw.text(pt, label, font=face, fill="black", anchor="mm")
            last = bottom
    canvas.paste(image, (width, 0))
    return canvas


def prefixes(ctx, labels):
    ids = [ctx.encode(s) for s in labels]
    if (
        not ids
        or not ids[0]
        or any(
            len(x) != len(ids[0]) or ctx.tok.decode(x, skip_special_tokens=True) != text
            for x, text in zip(ids, labels, strict=True)
        )
    ):
        raise ValueError("Identifiers did not survive equal-length encoding")
    sites = [i for i, column in enumerate(zip(*ids, strict=True)) if len(set(column)) > 1]
    if len(labels) > 1 and (len(sites) != 1 or sites[0] == len(ids[0]) - 1):
        raise ValueError("Require exactly one differing token before the common query")
    return ids


def extract(text, wanted, labels, *, supplied):
    """A free scan must emit the requested label. Stop on any next literal marker."""
    if not supplied:
        _, hit, text = text.partition(wanted)
        if not hit:
            return ""
    cuts = [text.index(k) for k in labels if k in text]
    return text[: min(cuts) if cuts else None].strip()


@torch.inference_mode()
def complete(ctx, emb, pos, mask, visual, prompts, limit):
    """Prefill each canvas once, then branch its cache for multiple labels.

    prompts is a sequence of (canvas index, label token list) pairs. The returned
    readings contain only the freely generated part. The prefix counts toward the budget.
    """
    if len(prompts) < 2 or not mask.all() or mask.shape != emb.shape[:2]:
        raise ValueError("Expected at least two unpadded queries")
    images, sequences = zip(*prompts, strict=True)
    ids = torch.tensor(sequences, device=emb.device, dtype=torch.long)
    if ids.ndim != 2 or not 0 < ids.shape[1] < limit:
        raise ValueError("Insufficient budget for labels")
    which = ids.new_tensor(images)
    if not torch.equal(pos, pos[:, :1].expand_as(pos)):
        raise ValueError("Canvases do not share positions")
    initial = ctx.lm(
        inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=True
    ).past_key_values
    cache = mix(initial, visual, which[:, None].expand(-1, 3))
    del initial
    p = pos[..., -1:].index_select(1, which)
    attn = mask.index_select(0, which)
    for j in range(ids.shape[1]):
        p = p + 1
        attn = torch.cat((attn, attn.new_ones(len(prompts), 1)), dim=1)
        q = ctx.lm.embed_tokens(ids[:, j : j + 1])
        if j + 1 < ids.shape[1]:
            cache = ctx.lm(
                inputs_embeds=q,
                position_ids=p,
                attention_mask=attn,
                past_key_values=cache,
                use_cache=True,
            ).past_key_values
    return greedy(ctx, q, p, attn, cache, limit - ids.shape[1])


@torch.inference_mode()
def read_rows(ctx, image, centers, labels, font, *, width=99, size=42, limit=160):
    """Request every labelled row. Coordinates come from the caller, never from target text."""
    img = attach(image, centers, labels, font, width=width, size=size)
    ids = prefixes(ctx, labels)
    batch = ctx.prepare([img], "text")
    emb, pos = ctx.visual(batch)
    token = ctx.model.config.image_token_id
    visual_rows(batch, token, ctx.proc.image_processor.merge_size, pos)
    outputs, _ = complete(
        ctx,
        emb,
        pos,
        batch["attention_mask"],
        batch["input_ids"][0] == token,
        [(0, seq) for seq in ids],
        limit,
    )
    return [
        dict(
            answer=extract(r["pred"], tag, labels, supplied=True),
            raw=r["pred"],
            truncated=r["truncated"],
        )
        for tag, r in zip(labels, outputs, strict=True)
    ]
