"""Local edit scoring with explicit uncertainty at ambiguous alignments."""

from .behavior import distance, edit_grid


def boundaries(gt, text, points):
    if gt == text:
        return {p: p for p in points}
    left = edit_grid(gt, text)
    right = edit_grid(gt[::-1], text[::-1])
    result = {}
    for i in points:
        candidates = [
            j
            for j in range(len(text) + 1)
            if left[i][j] + right[len(gt) - i][len(text) - j] == left[-1][-1]
        ]
        if len(candidates) == 1:
            result[i] = candidates[0]
    return result


def score_document(row, raw):
    output = "".join(raw.split())
    gt = row["gt"]
    targets = row["targets"]
    points = {m[key] for m in targets for key in ("start", "stop")}
    borders = boundaries(gt, output, points)
    spans = []
    outside = 0
    last = previous = 0
    valid = True
    for m in sorted(targets, key=lambda t: t["start"]):
        a, b = m["start"], m["stop"]
        i, j = borders.get(a), borders.get(b)
        # An exact single edit has an unambiguous whole-document reading even
        # when minimum edit paths disagree on the repeated character.
        if m["changed_on"] and row["count"] == 1 and output == row["canonical"]:
            i, j = a, a + len(m["normal"])
        value = None if i is None or j is None else output[i:j]
        if value is None:
            status = "unaligned"
        elif value == m["visible"]:
            status = "faithful"
        elif value == m["normal"] and m["changed_on"]:
            status = "restored"
        elif len(value) != len(m["visible"]):
            status = "unaligned"
        else:
            status = "other"
        spans.append(dict(**m, observed=value, status=status, output_start=i, output_stop=j))
        if m["changed_on"]:
            valid &= i is not None and j is not None
            if valid:
                outside += distance(gt[last:a], output[previous:i])
                last, previous = b, j
    n = len(gt) - sum(len(m["visible"]) for m in targets if m["changed_on"])
    return dict(
        output=output,
        exact=output == gt,
        cer=distance(gt, output) / len(gt),
        outside_cer=(outside + distance(gt[last:], output[previous:])) / n if valid and n else None,
        spans=spans,
    )
