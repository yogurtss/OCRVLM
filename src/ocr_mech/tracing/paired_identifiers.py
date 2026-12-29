"""Select one of two contiguous lines with a forced digit on the native OCR prompt."""

from __future__ import annotations

from math import ceil

from PIL import Image
import torch

from ..interventions.tagged_lines import attach, complete, prefixes
from .line_identifiers import VIEWS, splice
from .stop_probe import visual_rows

EXTRA = ("roll_forward", "roll_backward")


def geometry(height):
    if height < 20:
        raise ValueError("Expected two legible rows")
    return (round(height / 4), round(height * 3 / 4)), round(height * 0.63), round(height * 0.26)


def halves(image):
    """Split at the horizontal midpoint. Share one row when height is odd."""
    w, h = image.size
    windows = [(0, 0, w, (h + 1) // 2), (0, h // 2, w, h)]
    masks, crops = [], []
    for box in windows:
        crop = image.crop(box)
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(crop, box[:2])
        masks.append(canvas)
        crops.append(crop)
    return masks, crops


def matched_controls(emb, grid, cols):
    """Add rotated deltas with the same per-token L2 norm before dtype rounding."""
    if len(emb) != 3 or not 0 < cols < grid.size(1) or emb.size(-1) < 3:
        raise ValueError("Need two layouts, a blank margin and nonempty regions")
    sites = grid[:, :cols].flatten()
    clean = emb[0, sites].float()
    delta = emb[1, sites].float() - clean
    gap = torch.linalg.vector_norm(delta)
    if not gap > 0:
        raise ValueError("The visual encoder cannot distinguish the tag layouts")
    controls, ratios = [], []
    shift = emb.size(-1) // 3
    for k in (shift, -shift):
        item = emb[0].clone()
        item[sites] = (clean + torch.roll(delta, shifts=k, dims=-1)).to(item.dtype)
        ratios.append(float(torch.linalg.vector_norm(item[sites].float() - clean) / gap))
        controls.append(item)
    return torch.stack(controls), ratios


@torch.inference_mode()
def run(ctx, scene, labels, font, limit=160):
    """Only pixels, a font and externally specified identifiers are available here."""
    centers, width, size = geometry(scene.height)
    images = [
        attach(scene, centers, layout, font, width=width, size=size)
        for layout in (labels, labels[::-1], ("", ""))
    ]
    batch = ctx.prepare(images, "text")
    original, pos = ctx.visual(batch)
    token = ctx.model.config.image_token_id
    grid = visual_rows(batch, token, ctx.proc.image_processor.merge_size, pos)
    cols = ceil(width * grid.size(1) / images[0].width)
    changes, norms = splice(original, grid, cols)
    control, ratios = matched_controls(original, grid, cols)
    full = torch.cat((changes, control))
    sequences = prefixes(ctx, labels)
    names = VIEWS + EXTRA
    requests = [(j, ids) for j in range(len(names)) for ids in sequences]
    requests.insert(0, requests[0])
    answers, gap = complete(
        ctx,
        full,
        pos[:, :1].expand(-1, len(full), -1).contiguous(),
        batch["attention_mask"][:1].expand(len(full), -1).contiguous(),
        batch["input_ids"][0] == token,
        requests,
        limit,
    )
    duplicate = answers.pop(0)
    if not gap >= 0 or len(answers) != 2 * len(names):
        raise ValueError("Invalid or incomplete requests")
    native = dict(zip(VIEWS[:3], ctx.greedy(batch, limit), strict=True))
    masks, crops = halves(scene)
    whole, top, bottom = ctx.greedy(ctx.prepare([scene, *masks], "text"), limit)
    return dict(
        grid=list(grid.shape),
        columns=cols,
        prefix=sequences,
        shifts=norms,
        control_ratios=ratios,
        duplicate=answers[0]["ids"] == duplicate["ids"],
        drift=gap,
        native=native,
        forced={name: answers[2 * i : 2 * i + 2] for i, name in enumerate(names)},
        original=whole,
        masked=[top, bottom],
        cropped=list(ctx.greedy(ctx.prepare(crops, "text"), limit)),
    )
