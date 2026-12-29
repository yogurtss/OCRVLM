"""No annotations enter recognize(). Label-pair scoring is a later, separate experiment."""

import torch

from ..interventions.word_views import word_views, pool, one_edit
from ..interventions.word_check import contrast


def read_ctc(ctc, image, views):
    raw, _ = ctc.read(image)
    out = {"raw": dict(pred=raw, truncated=False)}
    for k, (pred, _) in zip(views, ctc.read_bands(list(views.values())), strict=True):
        out[k] = dict(pred=pred, truncated=False)
    return out


@torch.inference_mode()
def recognize(context, image, auxiliary=None, limit=48):
    """The raw word crop is unmodified. The other six views share shape and prompt."""
    views, design = word_views(image)
    raw = next(context.greedy(context.prepare([image], "text"), limit=limit))
    batch = context.prepare(list(views.values()), "text")
    matrix = batch["image_grid_thw"]
    if not torch.equal(matrix, matrix[:1].expand_as(matrix)):
        raise ValueError("Image grid changed within the candidate set")
    readings = {"raw": raw, **dict(zip(views, context.greedy(batch, limit=limit), strict=True))}
    candidates = pool(readings, auxiliary)
    old = candidates["raw"]
    checks = {}
    for key in ("single_vote", "ctc_single", "gap", "parts", "spaced", "reverse", "padded"):
        other = candidates.get(key, old)
        if old == other or other in checks or raw["truncated"]:
            continue
        if one_edit(old, other) is not None:
            checks[other] = contrast(context, image, old, other)
    return dict(
        readings=readings,
        design=design,
        grid=matrix[0].tolist(),
        checks=checks,
        candidates=candidates,
    )


def label_pair(ctx, image, row):
    """Known-word evidence contrast only, never supplied to candidate selection."""
    if not row["alternative"]:
        return {}
    regular, changed = (
        (row["gt"], row["alternative"])
        if row["kind"] == "regular"
        else (row["alternative"], row["gt"])
    )
    if one_edit(regular, changed) is None:
        return {}
    result = {"estimated": contrast(ctx, image, regular, changed)}
    if "cell" in row["meta"]:
        result["exact"] = contrast(ctx, image, regular, changed, rect=row["meta"]["cell"])
    return result
