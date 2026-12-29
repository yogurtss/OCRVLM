"""Substitution-only checks for independently segmented Chinese lines."""

from . import ink_candidates, visual_decode, word_branches


def candidates(text, reading):
    cells = reading["cells"]
    if len(text) != len(cells) or any(not "\u4e00" <= c <= "\u9fff" for c in text):
        return []
    pool = []
    for i, (old, cell) in enumerate(zip(text, cells, strict=True)):
        if old == cell["char"] or cell["score"] < 0.70 or cell["gap"] < 0.015:
            continue
        # A conservative lower bound on the gap to any other character.
        pool.append(
            {
                "old": old,
                "new": cell["char"],
                "box": cell["box"],
                "start": i,
                "gain": cell["gap"],
                "cost": max(0.0, 1.0 - cell["score"]),
                "beta": 1.0,
            }
        )
    top = sorted(pool, key=ink_candidates.strength, reverse=True)[:3]
    return sorted(top, key=lambda e: e["start"])


def score(ctx, image, text, edit, limit):
    """Allow the end of a VLM token to fall up to three characters past the cell."""
    i = edit["start"]
    for j in range(i + 1, min(i + 4, len(text)) + 1):
        adjusted = dict(edit, old=text[i:j], new=edit["new"] + text[i + 1 : j])
        out = word_branches.compare(ctx, image, text[:i], adjusted, text[j:], limit)
        if out.get("skipped") != "boundary":
            return dict(**out, extra=j - i - 1)
    return {"skipped": "boundary"}


def review(ctx, image, draft, reading, limit):
    source = draft["pred"]
    pool = [] if draft["truncated"] else candidates(source, reading)
    changes = [score(ctx, image, source, e, limit) for e in pool]
    result = {"template": ink_candidates.apply(source, pool)}
    for mode in ("lm", "no_mask", "distant", "guided"):
        keep = [e for e, s in zip(pool, changes, strict=True) if visual_decode.accepts(e, s, mode)]
        result[mode] = visual_decode.finish(ctx, source, keep, limit)["pred"]
    return {"texts": result, "edits": pool, "scores": changes}
