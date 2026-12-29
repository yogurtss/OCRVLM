"""Recheck content using the same physical region as the prefiltered VLM read."""

import torch

from .isolated_line import checked
from .line_scope import Band


@torch.inference_mode()
def review(context, ctc, image, cached, limit, *, primary, width_margin):
    """The only needed input prediction is line_prefilter, including its pixel decision."""
    masked = cached["masked_input"]
    if not cached["pred"] or cached["at_limit"]:
        return (
            cached["pred"],
            cached["n_tokens"],
            dict(route="unchanged", triggers=0, reason="incomplete", masked_input=masked),
        )
    source = Band(**cached["band"]).isolate(image) if masked else image
    text, n, info = checked(context, ctc, source, cached, limit, primary, width_margin)
    return text, n, dict(info, masked_input=masked)
