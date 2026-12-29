"""Mark where a transcription should start and end without removing any original ink."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont
import torch

from .line_prefilter import prepare_line
from .tagged_lines import complete, prefixes

VIEWS = ("blank", "start", "end", "both")


def geometry(image):
    """Use the same decision about scope as the pixel prefilter, without applying its mask."""
    _, info = prepare_line(image)
    if not info["masked_input"]:
        return None
    slope = info["band"]["slope"]
    h = image.height
    return dict(
        width=max(16, round(h * 1.05)),
        size=max(6, round(h * 0.4)),
        left=round(h * min(0.76, max(0.24, 0.5 - 0.5 * slope))),
        right=round(h * min(0.76, max(0.24, 0.5 + 0.5 * slope))),
    )


def render(image, labels, font, spec):
    """Return the same-sized four matched canvases with neither, left, right or both marks."""
    w, h = image.size
    pad = spec["width"]
    face = ImageFont.truetype(str(font), spec["size"])
    marks = []
    for y, label in zip((spec["left"], spec["right"]), labels, strict=True):
        box = Image.new("RGB", (pad, h), "white")
        draw = ImageDraw.Draw(box)
        xy = (round(pad / 2), y)
        x0, y0, x1, y1 = draw.textbbox(xy, label, font=face, anchor="mm")
        if x0 < 0 or y0 < 0 or x1 > pad or y1 > h:
            raise ValueError("Clipped tag")
        draw.text(xy, label, font=face, anchor="mm", fill="black")
        marks.append(box)
    result = []
    for i in range(4):
        canvas = Image.new("RGB", (w + 2 * pad, h), "white")
        canvas.paste(image, (pad, 0))
        if i & 1:
            canvas.paste(marks[0], (0, 0))
        if i & 2:
            canvas.paste(marks[1], (w + pad, 0))
        result.append(canvas)
    return result


@torch.inference_mode()
def observe(ctx, image, labels, font, spec, limit=160):
    frames = render(image, labels, font, spec)
    batch = ctx.prepare(frames, "text")
    emb, pos = ctx.visual(batch)
    token = ctx.model.config.image_token_id
    shape = batch["image_grid_thw"]
    if not torch.equal(shape, shape[:1].expand_as(shape)):
        raise ValueError("Expected equal canvas grids")
    merge = ctx.proc.image_processor.merge_size
    t, h, w = shape[0].tolist()
    # No spatial swapping here. Narrow crops can collapse to a single merged row.
    if t != 1 or h % merge or w % merge:
        raise ValueError("Invalid canvas grid")
    grid = [h // merge, w // merge]
    words = batch["input_ids"]
    if (
        not torch.equal(words, words[:1].expand_as(words))
        or int((words[0] == token).sum()) != grid[0] * grid[1]
    ):
        raise ValueError("Unexpected number of image tokens")
    ids = prefixes(ctx, labels)
    # Duplicate the first condition to check exact replay at the first free query.
    prompts = [(i, ids[0]) for i in [0, 0, 1, 2, 3]]
    out, drift = complete(
        ctx, emb, pos, batch["attention_mask"], batch["input_ids"][0] == token, prompts, limit
    )
    same = out.pop(0)
    native = list(ctx.greedy(batch, limit))
    return dict(
        grid=grid,
        prefix=ids[0],
        drift=drift,
        duplicate=same["ids"] == out[0]["ids"],
        forced=dict(zip(VIEWS, out, strict=True)),
        native=dict(zip(VIEWS, native, strict=True)),
    )


def extract(text, labels, *, forced=True):
    """Only return a closed interval with at least four content characters inside."""
    from .line_scope import letters

    if not forced:
        _, present, text = text.partition(labels[0])
        if not present:
            return None
    body, end, _ = text.partition(labels[1])
    if not end or labels[0] in body or "�" in body or "\n" in body.strip():
        return None
    return body.strip() if len(letters(body)) >= 4 else None


def controls(baseline, record, labels):
    """Select entire strings, retaining the baseline when the end delimiter is not observed."""
    from .border_ink import changed_boundary
    from .center_strip import shortening_or_retry

    old = baseline["pred"]
    out = {}
    for branch in ("forced", "native"):
        for view in VIEWS:
            name = f"{branch}_{view}"
            r = record.get(branch, {}).get(view)
            text = r["pred"] if r else ""
            closed = extract(text, labels, forced=branch == "forced")
            out[name] = closed or old
            first = text.partition(labels[1])[0]
            if labels[0] in first:
                first = first.partition(labels[0])[-1]
            out[name + "_loose"] = (
                first.strip() if first.strip() and "�" not in first and not r["truncated"] else old
            )
    for branch in ("forced", "native"):
        y = out[branch + "_both"]
        ok = changed_boundary(old, y, baseline["at_limit"]) and shortening_or_retry(
            old, y, baseline["at_limit"]
        )
        out[branch + "_checked"] = y if ok else old
    return out
