"""Ask for a different slanted band only after a dense, unmasked first answer."""

from PIL import Image
import torch

from . import border_ink, cell_grid, edge_replay, isolated_line, ruled_paper


def candidate(image, first):
    if first["masked_input"] or first["at_limit"]:
        return None
    band, _ = edge_replay.request(image, first["pred"])
    if not band or border_ink.border_ratio(image, band)[0] < 0.25:
        return None
    if min(ruled_paper.rule_support(image)) >= 0.6 or cell_grid.detect(image):
        return None
    return band


def choose(first, fields, alternative):
    raw = first["pred"]
    second = (
        alternative is not None and not first["masked_input"] and not first["at_limit"]
        and not alternative["truncated"] and isolated_line.shorter(raw, alternative["pred"])
        and border_ink.changed_boundary(raw, alternative["pred"], False)
    )
    one = alternative["pred"] if second else raw
    joint = alternative["pred"] if second else fields["pred"]
    return dict(
        grid_line=raw, grid_fields=fields["pred"], retry_line=one, retry_fields=joint,
        newline_line=one if "\n" in raw else raw,
        newline_fields=joint if "\n" in raw else fields["pred"],
    )


def reread(decoder, image, band, limit):
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    inputs = decoder.adapter.prepare(band.isolate(image), meta)
    pred, n, _ = decoder.decode(inputs, "text", limit, "baseline")
    return dict(pred=pred, truncated=n >= limit)


@torch.inference_mode()
def transcribe(reader, path):
    if reader.scope != "line" or reader.method not in {"grid_line", "grid_fields"}:
        raise ValueError("Expected a grid line reader")
    decoder = reader.decoder
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    first = decoder.predict(path, meta, "grid_line", {})
    with Image.open(path) as f:
        image = f.convert("RGB")
    band = candidate(image, first)
    retry = None
    if band is not None:
        limit = decoder.cfg["runtime"]["max_new_tokens"]["text"]
        retry = reread(decoder, image, band, limit)
    selected = choose(first, first, retry)["retry_line"]
    accepted = selected != first["pred"]
    if not accepted and reader.method == "grid_fields":
        selected = decoder.predict(path, meta, "grid_fields", {"grid_line": first})["pred"]
    return dict(pred=selected, initial=first["pred"], retried=band is not None, accepted=accepted)
