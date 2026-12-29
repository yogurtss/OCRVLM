from itertools import zip_longest


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def edit_grid(a, b):
    # Among minimum-edit alignments prefer fewer insertions/deletions.
    scale = len(a) + len(b) + 1
    gap = scale + 1
    grid = [[j * gap for j in range(len(b) + 1)]]
    for i, x in enumerate(a, 1):
        row = [i * gap]
        for j, y in enumerate(b, 1):
            row.append(min(grid[-1][j] + gap, row[-1] + gap, grid[-1][j - 1] + scale * (x != y)))
        grid.append(row)
    return grid


def aligned_intervals(gt, text, spans):
    """Project same-length intervals only if both optimal alignment boundaries are unique."""
    if gt == text:
        return list(spans)
    fwd = edit_grid(gt, text)
    rev = edit_grid(gt[::-1], text[::-1])
    n, m = len(gt), len(text)
    best = fwd[n][m]
    boundaries = {}
    for start, stop in spans:
        for i in (start, stop):
            boundaries[i] = [j for j in range(m + 1) if fwd[i][j] + rev[n - i][m - j] == best]
    results = []
    for i, j in spans:
        left, right = boundaries[i], boundaries[j]
        if len(left) == len(right) == 1 and right[0] - left[0] == j - i:
            results.append((left[0], right[0]))
        else:
            results.append(None)
    return results


def aligned_spans(gt, text, spans):
    """Accept only a unique contiguous output interval for each edited span."""
    return [text[i[0] : i[1]] if i else None for i in aligned_intervals(gt, text, spans)]


def score(row, output):
    gt, canonical = row["gt"], row["canonical"]
    first = next((i for i, (a, b) in enumerate(zip_longest(gt, output)) if a != b), None)
    # Target is the final span. Exact left anchor and length avoid crediting shifted outputs.
    aligned = len(gt) == len(output) and output.startswith(row["prefix_gt"])
    if output == gt:
        error = "exact"
    elif len(output) < len(gt):
        error = "omission"
    elif len(output) > len(gt):
        error = (
            "repeat"
            if any(output[i] == output[i - 1] for i in range(1, len(output)))
            else "insertion"
        )
    elif sorted(gt) == sorted(output):
        error = "reordered"
    else:
        error = "substitution"
    return dict(
        output=output,
        cer=distance(gt, output) / len(gt),
        wer=distance(gt.split(), output.split()) / len(gt.split())
        if row["language"] == "en"
        else None,
        exact=output == gt,
        first_difference=first,
        error=error,
        aligned=aligned,
        restored=output == canonical if gt != canonical else None,
        other_error=output not in (gt, canonical),
    )


def summarize(rows):
    n = len(rows)
    changed = [r for r in rows if r["restored"] is not None]
    restored = sum(r["restored"] for r in changed)
    aligned = sum(r["aligned"] for r in changed)
    return dict(
        n=n,
        exact=sum(r["exact"] for r in rows) / n,
        cer=sum(r["cer"] for r in rows) / n,
        changed=len(changed),
        restored=restored,
        aligned=aligned,
        srr=restored / aligned if aligned else None,
        srr_lower=restored / len(changed) if changed else None,
        unaligned=1 - aligned / len(changed) if changed else None,
        other_errors=sum(r["other_error"] for r in changed),
    )
