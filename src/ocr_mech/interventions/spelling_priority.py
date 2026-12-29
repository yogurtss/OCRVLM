"""Move approved word repairs ahead of a non-expansion whole-block switch."""

from __future__ import annotations

from PIL import Image
import torch

from . import block_check, paragraph_rows


LOCAL = "local_first"
PRINTED = "printed_first"
UNCHANGED = ("rows", "parts", "edge", "gap", "original")
SAVED = ("baseline", "review", "document_extent", "block_check", "block_major", "block_no_gap",
         "spelling_gap", "printed_agreement")


def decide(choices, route, extent_reason):
    """The only swap is between an ordinary grid switch and a supported spelling."""
    data = {k: choices[k] for k in SAVED}
    raw = data["baseline"]
    if route not in (*UNCHANGED, "grid"):
        raise ValueError("Unknown paragraph route")
    if (route == "original") != (data["block_check"] == raw):
        raise ValueError("Inconsistent paragraph switch")
    if route == "grid" and data["document_extent"] != data["block_check"]:
        raise ValueError("Mismatched grid output")
    movable = route == "grid" and extent_reason not in {"expanded", "retry"}
    for name, old, proposal in (
        (LOCAL, "block_check", "spelling_gap"), (PRINTED, "block_no_gap", "printed_agreement")
    ):
        data[name] = data[proposal] if movable and data[proposal] != raw else data[old]
    return dict(choices=data, route=route, movable=movable)


@torch.inference_mode()
def read_block(reader, path):
    """Use the standard block reader's decodes once. Keep alternatives for the order test."""
    if reader.method != block_check.METHOD or reader.scope != "paragraph":
        raise ValueError("Expected the revised paragraph reader")
    decoder = reader.decoder
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    cache = {}
    for key in reader.steps:
        cache[key] = decoder.predict(path, meta, key, cache)
    base, printed = cache["baseline"], cache["printed_agreement"]
    with Image.open(path) as f:
        image = f.convert("RGB")
    rows = paragraph_rows.observe(
        decoder.adapter, decoder.decode, image, base, reader.limit,
        scale=reader.zoom["scale"], area=reader.zoom["area"],
    )
    checks = block_check.inspect(
        decoder.context, image, base, printed, limit=reader.limit, controls=False
    )
    extent = cache["document_extent"]
    outputs, route = block_check.choose(
        image, base, cache["document_evidence"], extent,
        cache["paragraph_coverage"], printed, rows, checks,
    )
    return decide(outputs, route, extent["reason"])
