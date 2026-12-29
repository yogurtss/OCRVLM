"""Cross a visible identifier and one generated digit, then swap spatial features."""

from __future__ import annotations

from math import ceil

import torch

from ..interventions.tagged_lines import attach, complete, prefixes
from .stop_probe import visual_rows

MARGIN = 99
CENTERS = (40, 112)
VIEWS = ("home", "swapped", "unmarked", "margin_swap", "body_swap")


def splice(emb, grid, margin_cols):
    """The two original canvases differ only by the order of their printed margin labels."""
    if len(emb) != 3 or grid.ndim != 2 or not 0 < margin_cols < grid.shape[1]:
        raise ValueError("Expected three views and two nonempty spatial subsets")
    left = grid[:, :margin_cols].flatten()
    right = grid[:, margin_cols:].flatten()
    flipped = []
    gaps = {}
    for name, where in (("margin", left), ("body", right)):
        result = emb[0].clone()
        result[where] = emb[1, where]
        flipped.append(result)
        gaps[name] = float(torch.linalg.vector_norm((emb[0, where] - emb[1, where]).float()))
    restored = flipped[0].clone()
    restored[right] = flipped[1][right]
    if not torch.equal(restored, emb[1]):
        raise ValueError("Vision splice altered other embeddings")
    return torch.cat((emb, torch.stack(flipped))), gaps


@torch.inference_mode()
def probe(ctx, scene, labels, font, limit=160):
    images = [
        attach(scene, CENTERS, row_tags, font, width=MARGIN)
        for row_tags in (labels, labels[::-1], ("", ""))
    ]
    batch = ctx.prepare(images, "text")
    original, pos = ctx.visual(batch)
    token = ctx.model.config.image_token_id
    grid = visual_rows(batch, token, ctx.proc.image_processor.merge_size, pos)
    columns = ceil(MARGIN * grid.size(1) / images[0].width)
    emb, gaps = splice(original, grid, columns)
    label_ids = prefixes(ctx, labels)
    # The first two branches are identical. Only one forced token changes between the requests.
    requests = [(j, ids) for j in range(len(VIEWS)) for ids in label_ids]
    requests.insert(0, requests[0])
    suffixes, drift = complete(
        ctx,
        emb,
        pos[:, :1].expand(-1, len(emb), -1).contiguous(),
        batch["attention_mask"][:1].expand(len(emb), -1).contiguous(),
        batch["input_ids"][0] == token,
        requests,
        limit,
    )
    if not drift >= 0:
        raise ValueError("Invalid identity check")
    duplicate = suffixes.pop(0)
    forced = {v: suffixes[2 * i : 2 * i + 2] for i, v in enumerate(VIEWS)}
    scans = list(ctx.greedy(batch, limit))
    if len(scans) != len(images):
        raise ValueError("Incomplete full readings")
    return dict(
        grid=list(grid.shape),
        columns=columns,
        shifts=gaps,
        prefix=label_ids,
        duplicate=duplicate["ids"] == suffixes[0]["ids"],
        drift=drift,
        forced=forced,
        native=dict(zip(VIEWS[:3], scans, strict=True)),
    )
