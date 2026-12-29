"""Separate projected sites with and without any pixel change after preprocessing."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
import torch

from .free_routes import greedy
from .stop_probe import matched_sites, replace_sites, visual_rows
from .stop_routes import prefix_cache


def calibrate(processor, h, w):
    """Infer the flattened raw-patch to merged-site map, checking actual processor output."""
    if not (1 <= h <= 256 and 1 <= w <= 256):
        raise ValueError("Grid unsupported by byte coordinate markers")
    m = processor.merge_size
    scale = processor.patch_size * m
    images = []
    for dim in np.indices((h, w)):
        plane = (dim * 255 // max(1, int(dim.max()))).astype(np.uint8)
        raster = plane.repeat(scale, 0).repeat(scale, 1)
        images.append(Image.fromarray(raster).convert("RGB"))
    batch = processor(images=images, do_resize=False, return_tensors="pt")
    if batch["image_grid_thw"].tolist() != [[1, h * m, w * m]] * 2:
        raise ValueError("Processor resized the coordinate markers")
    n = h * w * m * m
    x = batch["pixel_values"]
    if x.size(0) != 2 * n:
        raise ValueError("Unexpected raw patch count")
    coords = []
    for axis, length in zip(x.reshape(2, n, -1), (h, w), strict=True):
        values = axis.float().mean(dim=1)
        levels, index = torch.unique(values, sorted=True, return_inverse=True)
        if len(levels) != length or not torch.isfinite(levels).all():
            raise ValueError("Coordinate markers did not survive preprocessing")
        coords.append(index)
    site = coords[0] * w + coords[1]
    if not (site.bincount(minlength=h * w) == m * m).all():
        raise ValueError("Some visual sites do not have a full patch group")
    return site, x[0].numel()


def support(a, b, mapping, grid):
    """Use all channels of every unmerged patch to determine the changed set."""
    if a.shape != b.shape or len(a) != len(mapping) or grid.ndim != 2:
        raise ValueError("Shape mismatch in raw patches")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid visual inputs")
    changed = (a != b).flatten(1).any(dim=1)
    mask = torch.zeros(grid.numel(), dtype=torch.bool, device=grid.device)
    mask[mapping[changed]] = True
    return grid.flatten()[mask], grid.flatten()[~mask]


def split_views(a, b, local, context, *, controls):
    """Swap a complete partition in both orders, and compare equal-energy interventions."""
    sites = torch.cat((local, context))
    if (
        a.shape != b.shape or a.ndim != 2 or not len(sites) or a.size(1) < 3
        or len(torch.unique(sites)) != len(sites)
        or sites.min() < 0 or sites.max() >= len(a)
    ):
        raise ValueError("Need disjoint local and context sites")
    left = replace_sites(a, b, local)
    right = replace_sites(a, b, context)
    if not torch.equal(replace_sites(left, b, context), b):
        raise ValueError("Non-image features differ")
    views = dict(local=left, context=right)
    norms = [float((a[idx].float() - b[idx].float()).norm()) for idx in (local, context)]
    if not all(math.isfinite(x) for x in norms):
        raise ValueError("Invalid intervention norm")
    diagnostics = dict(
        sites=len(sites), changed=len(local), local_norm=norms[0], context_norm=norms[1]
    )
    if not controls:
        return views, diagnostics
    budget = min(norms)
    ratios = []
    for key, idx in (("equal_local", local), ("equal_context", context)):
        views[key] = matched_sites(a, b, idx, budget) if budget else a.clone()
        if budget:
            ratios.append(float((views[key][idx].float() - a[idx].float()).norm()) / budget)
    offset = a.size(1) // 3
    delta = b[local].float() - a[local].float()
    for key, shift in (("forward", offset), ("backward", -offset)):
        view = a.clone()
        view[local] = (a[local].float() + delta.roll(shift, dims=1)).to(a.dtype)
        views[key] = view
        if norms[0]:
            ratios.append(float((view[local].float() - a[local].float()).norm()) / norms[0])
    if not all(math.isfinite(x) for x in ratios):
        raise ValueError("Invalid control norm ratio")
    return views, dict(diagnostics, ratios=ratios, zero=not budget)


@torch.inference_mode()
def measure(ctx, views, maps, *, limit=160):
    """Free decoding from each full prompt. No reference tokens or cached answers enter here."""
    batch = ctx.prepare([views[k] for k in ("original", "swapped", "blank")], "text")
    emb, pos = ctx.visual(batch)
    processor = ctx.proc.image_processor
    grid = visual_rows(batch, ctx.model.config.image_token_id, processor.merge_size, pos)
    shape = tuple(grid.shape)
    if shape not in maps:
        maps[shape] = calibrate(processor, *shape)
    mapping, size = maps[shape]
    mapping = mapping.to(grid.device)
    raw = batch["pixel_values"]
    if len(raw) != len(mapping) * 3 or raw[0].numel() != size:
        raise ValueError("Marker and experiment patches do not agree")
    if not batch["attention_mask"].all() or int(grid.max()) >= emb.shape[1] - 1 or limit <= 0:
        raise ValueError("Expected unpadded images and a final common query")
    pixels = raw.reshape(3, len(mapping), -1)
    a, b, blank = emb
    copies = dict(
        original=a, duplicate=replace_sites(a, a, grid.flatten()), swapped=b, blank=blank,
    )
    metadata = {}
    for i, prefix in ((1, ""), (2, "blank_")):
        local, context = support(pixels[0], pixels[i], mapping, grid)
        variants, info = split_views(a, emb[i], local, context, controls=i == 1)
        copies.update({prefix + name: value for name, value in variants.items()})
        metadata["swap" if i == 1 else "erase"] = info
    values = torch.stack(list(copies.values()))
    p = pos[:, :1].expand(-1, len(values), -1).contiguous()
    mask = batch["attention_mask"][:1].expand(len(values), -1).contiguous()
    cache = prefix_cache(ctx, dict(inputs_embeds=values, position_ids=p, attention_mask=mask))
    responses, drift = greedy(ctx, values[:, -1:], p[..., -1:], mask, cache, limit)
    if not math.isfinite(drift):
        raise ValueError("Invalid identity error")
    return dict(
        grid=list(shape), identity=drift, reads=dict(zip(copies, responses, strict=True)),
        **metadata,
    )
