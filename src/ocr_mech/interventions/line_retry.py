"""Compose single-line re-reads while keeping expensive fallbacks conditional."""

import torch

from .center_strip import center_read
from .isolated_line import isolated_line


@torch.inference_mode()
def read_single(
    context,
    ctc,
    image,
    cached,
    limit,
    *,
    retry_only=False,
    primary=None,
    width_margin=None,
):
    """Try geometry, density, and optionally fields. A complete change stops the search."""
    first = {}
    if not retry_only or cached["at_limit"]:
        decision = center_read(context, image, cached, limit)
        if cached["at_limit"] or decision[0] != cached["pred"]:
            return decision
        first = decision[2]
    pred, size, info = isolated_line(
        context, ctc, image, cached, limit, primary=primary, width_margin=width_margin
    )
    return pred, size, dict(info, center_attempt=first) if first else info
