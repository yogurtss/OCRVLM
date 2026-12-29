"""Both sides of a glyph intervention must be transcribed exactly by free generation."""

from __future__ import annotations

from collections import defaultdict

from .dataset_scores import paired_ci
from .word_regions import reads


def pair_table(rows, items, *, ctc=False):
    """Check each word pair and original document before resampling."""
    pairs = defaultdict(dict)
    for r, item in zip(rows, items, strict=True):
        pair, side = r["meta"]["pair"], r["kind"]
        if side not in {"changed", "regular"} or side in pairs[pair]:
            raise ValueError("Unknown or repeated pair condition")
        pairs[pair][side] = (r, reads(item, ctc))
    if not pairs:
        raise ValueError("Empty pairs")
    examples = []
    keys = None
    for record in pairs.values():
        if len(record) != 2:
            raise ValueError("Missing counterpart")
        (a, first), (b, second) = record["changed"], record["regular"]
        if (
            a["group_id"] != b["group_id"]
            or a["gt"] != b["alternative"]
            or b["gt"] != a["alternative"]
            or a["gt"] == b["gt"]
        ):
            raise ValueError("Incompatible word pair")
        if keys is None:
            keys = tuple(first)
        if set(keys) != set(first) or set(keys) != set(second):
            raise ValueError("Missing transcription")
        examples.append((a["group_id"], a["gt"], b["gt"], first, second))
    original = [(g, int(x["raw"] == a and y["raw"] == b), 1) for g, a, b, x, y in examples]
    for method in keys:
        rows = [(g, a, b, x[method], y[method]) for g, a, b, x, y in examples]
        now = [(g, int(x == a and y == b), 1) for g, a, b, x, y in rows]
        low, high = paired_ci(original, now)
        n = len(now)
        rescued = sum(v > u for (_, u, _), (_, v, _) in zip(original, now, strict=True))
        harmed = sum(v < u for (_, u, _), (_, v, _) in zip(original, now, strict=True))
        hits = sum(v for _, v, _ in now)
        yield dict(
            method=method,
            pairs=n,
            groups=len({g for g, *_ in rows}),
            changed_exact=sum(x == a for _, a, _, x, _ in rows),
            regular_exact=sum(y == b for _, _, b, _, y in rows),
            both_exact=hits,
            rate=hits / n,
            delta=(rescued - harmed) / n,
            low=low,
            high=high,
            rescued=rescued,
            harmed=harmed,
            both_regular=sum(x == y == b for _, _, b, x, y in rows),
            both_changed=sum(x == y == a for _, a, _, x, y in rows),
            insensitive=sum(x == y for _, _, _, x, y in rows),
            reversed=sum(x == b and y == a for _, a, b, x, y in rows),
        )
