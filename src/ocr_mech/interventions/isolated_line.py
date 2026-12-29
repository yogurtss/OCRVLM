"""Re-read a suspected line once, only accepting substantial shortening."""

from dataclasses import asdict

import torch

from .edge_replay import request
from .field_check import check_fields
from .line_scope import letters, suspect


def shorter(base, alternative):
    """Both the full and isolated lengths must support the same direction."""
    return (
        "\n" not in alternative
        and "�" not in alternative
        and len(letters(alternative)) < len(letters(base))
        and suspect(base, alternative)
    )


def checked(context, ctc, image, cached, limit, primary, width_margin):
    from .selective import selective_read

    policy = {k: v for k, v in primary.items() if k not in {"engine", "root"}}
    pred, n, info = selective_read(None, context, ctc, image, "text", cached, limit, **policy)
    final, details = check_fields(
        ctc,
        image,
        cached["pred"],
        dict(info, pred=pred),
        margin=primary["spans"]["margin"],
        width_margin=width_margin,
    )
    if final != pred:
        ids = context.encode(final)
        if ids and len(ids) < limit and context.tok.decode(ids, skip_special_tokens=True) == final:
            return (
                final,
                len(ids),
                dict(info, route="fields", fields=details, triggers=int(final != cached["pred"])),
            )
    return pred, n, dict(info, fields=details)


@torch.inference_mode()
def isolated_line(context, ctc, image, cached, limit, *, primary=None, width_margin=None):
    base = cached["pred"]
    if cached["at_limit"]:
        return base, cached["n_tokens"], dict(triggers=0, route="unchanged", reason="limit")
    band, reason = request(image, base)
    trace = dict(attempted=band is not None, reason=reason)
    if band is not None:
        masked = band.isolate(image)
        trial = next(context.greedy(context.prepare([masked], "text"), limit=limit))
        trace.update(band=asdict(band), tokens=len(trial["ids"]), truncated=trial["truncated"])
        if not trial["truncated"] and shorter(base, trial["pred"]):
            return (
                trial["pred"],
                len(trial["ids"]),
                dict(triggers=1, route="shorter", isolation=trace),
            )
    if primary is None:
        return base, cached["n_tokens"], dict(triggers=0, route="unchanged", isolation=trace)
    pred, n, stats = checked(context, ctc, image, cached, limit, primary, width_margin)
    return pred, n, dict(stats, isolation=trace)
