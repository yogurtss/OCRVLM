"""Check whether another sampling grid merely regrouped table text or changed notation."""

from __future__ import annotations

import re
from collections import Counter
import unicodedata

from ..metrics.public_mini import paddle_rectangles
from ..metrics.table_teds import parse_table_tree


def layout(text):
    """Keep cell positions and spans, without expanding a predicted unbounded colspan."""
    tree = parse_table_tree(paddle_rectangles(text))
    rows = []
    for tr in tree.children:
        row = tuple((c.rowspan, c.colspan, c.text) for c in tr.children)
        if not row:
            return ()
        rows.append(row)
    return tuple(rows)


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def topology(rows):
    return tuple(tuple((a, b) for a, b, s in row) for row in rows)


def signatures(rows):
    cells = [compact(c) for row in rows for a, b, c in row]
    # If every cell spans a single position, also read down each column.
    texts = {"".join(cells)}
    if (
        rows
        and len({len(row) for row in rows}) == 1
        and all(a == b == 1 for row in rows for a, b, c in row)
    ):
        texts.add("".join(compact(c) for col in zip(*rows, strict=True) for a, b, c in col))
    return texts - {""}


def markup(rows):
    return sum(len(re.findall(r"\\[a-zA-Z]+", c)) for row in rows for a, b, c in row)


def digits(rows):
    return Counter(d for row in rows for a, b, c in row for d in compact(c) if d.isdecimal())


def differences(before, after):
    """No semantic equivalence is assumed. Refusal means keeping the original transcript."""
    a, b = layout(before), layout(after)
    structure = topology(a) != topology(b)
    return dict(
        unparsed=not (a and b),
        reflow=structure and bool(signatures(a) & signatures(b)),
        notation=markup(a) > 0 and 2 * markup(b) < markup(a),
        lost_digit=bool(digits(a) - digits(b)),
        structure=structure,
    )


def controls(before, after):
    flags = differences(before, after)
    reflow = flags["reflow"] or flags["unparsed"]
    notation = flags["notation"] or flags["unparsed"]
    full = reflow or notation or flags["lost_digit"]
    return {
        "reflow": before if reflow else after,
        "notation": before if notation else after,
        "digits": before if flags["lost_digit"] or flags["unparsed"] else after,
        "structure": before if flags["structure"] or flags["unparsed"] else after,
        "preserve": before if full else after,
        "preserve_structure": before if full or flags["structure"] else after,
    }
