"""Remove a likely cut-off neighbour before decoding exactly once."""

from dataclasses import asdict

from .border_ink import border_ratio
from .center_strip import center_band
from .ruled_paper import rule_support


def prepare_line(image, *, min_border_ratio=0.25, rule_threshold=0.6):
    """Choose the image using only pixels. The caller must request one centered line."""
    if not 0 <= min_border_ratio <= 1 or not 0 < rule_threshold <= 1:
        raise ValueError("Invalid prefilter thresholds")
    band, reason = center_band(image)
    info = {"masked_input": False}
    if band is None:
        return image, dict(info, reason=reason)
    ratio, side = border_ratio(image, band)
    info.update(band=asdict(band), border_ratio=ratio, side=side)
    if ratio < min_border_ratio:
        return image, dict(info, reason="edge")
    top, bottom = rule_support(image)
    info.update(top_rule=top, bottom_rule=bottom)
    if min(top, bottom) >= rule_threshold:
        return image, dict(info, reason="ruled")
    return band.isolate(image), dict(info, masked_input=True, reason="clipped")
