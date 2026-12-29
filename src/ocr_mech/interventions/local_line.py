"""Mix only the changed positions of two frozen image encodings of one centered line."""

from __future__ import annotations

import torch

from ..tracing import local_sites
from ..tracing.pixel_support import split_views
from .cell_grid import detect
from .line_prefilter import prepare_line


def views(image):
    """Match the single-pass grid_line rule, without a minimum span."""
    masked, info = prepare_line(image)
    if info["masked_input"] and detect(image):
        return image, dict(info, masked_input=False, reason="grid")
    return masked, info


@torch.inference_mode()
def mix(ctx, image, changed, maps, limit, *, controls):
    x, _, a, b, pos, local, context = local_sites.partition(ctx, image, changed, maps)
    copies, geometry = split_views(a, b, local, context, controls=False)
    full = dict(original=a, masked=b, **copies) if controls else dict(local=copies["local"])
    reads = {
        key: local_sites.transcribe(ctx, state, pos, x["attention_mask"], limit)
        for key, state in full.items()
    }
    return dict(reads=reads, geometry=geometry)


@torch.inference_mode()
def read_line(ctx, image, limit=512):
    """One native generation. Both encodings are needed only if a mask is applied."""
    changed, info = views(image)
    if info["masked_input"]:
        result = mix(ctx, image, changed, {}, limit, controls=False)
        return dict(result["reads"]["local"], **info, **result["geometry"])
    batch = ctx.prepare([image], "text")
    return dict(local_sites.native(ctx, batch, limit), **info)
