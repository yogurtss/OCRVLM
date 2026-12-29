"""Control for multiple token sequences decoding to the same OCR draft."""

import torch

from . import word_branches


def restored(ctx, tokens):
    return ctx.tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def paths(ctx, draft, edit, extra, limit):
    """Keep the actual first-pass tokens on the old path.

    Splice the alternative at the longest shared *text* boundary before the
    canonical divergence. No partial UTF-8 characters and no changed lookahead.
    """
    text, actual = draft["pred"], draft["ids"]
    left = edit["start"]
    right = left + len(edit["old"]) + extra
    before, tail = text[:left], text[right:]
    old = text[left:right]
    new = edit["new"] + text[left + len(edit["old"]) : right]
    if not old.startswith(edit["old"]) or restored(ctx, actual) != text:
        raise ValueError("Stale token history")
    original = word_branches.branches(ctx, before, old, new, tail, limit)
    if original is None:
        return "boundary", None
    a, b, i = original
    sequence = actual + [ctx.tok.eos_token_id]
    if sequence[: len(a)] == a:
        return "same", original
    cuts = {}
    for n in range(len(actual) + 1):
        prefix = restored(ctx, actual[:n])
        if "\ufffd" not in prefix and text.startswith(prefix):
            cuts[prefix] = n
    end = cuts.get(text[:right])
    if end is None or sequence[end] != a[-1]:
        return "lookahead", None
    for k in range(i, -1, -1):
        prefix = restored(ctx, a[:k])
        if prefix in cuts:
            break
    else:
        raise ValueError("No shared beginning of decoded text")
    old_ids = sequence[: end + 1]
    new_ids = actual[: cuts[prefix]] + b[k:]
    if len(new_ids) > limit or restored(ctx, new_ids[:-1]) != before + new:
        return "splice", None
    start = next((j for j, (x, y) in enumerate(zip(old_ids, new_ids)) if x != y), None)
    if start is None:
        return "ambiguous", None
    return "different", (old_ids, new_ids, start)


@torch.inference_mode()
def scores(ctx, image, edit, paths, reference):
    """Hold the pixels, common next token and ranking rule fixed for both paths."""
    images, control = word_branches.views(image, edit["box"])
    batch = ctx.prepare(images, "text")
    if (
        control != reference["control_box"]
        or batch["image_grid_thw"].tolist() != [reference["grid"]] * 3
    ):
        raise ValueError("Changed pixel views")
    old, new, start = paths
    a, b, first, drift = word_branches.paired_scores(ctx, ctx.visual(batch), old, new, start)
    native, blank, distant = (b - a).tolist()
    ranks = [(first[0] > first[0, seq[start]]).sum().item() + 1 for seq in (old, new)]
    return {
        "native": native,
        "blank": blank,
        "away": distant,
        "ranks": ranks,
        "index": start,
        "lengths": [len(seq) - start - 1 for seq in (old, new)],
        "query_drift": drift,
    }
