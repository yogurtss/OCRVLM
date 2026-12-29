"""Teacher-forced controls for unequal BPE merging, never used for decoding."""

from ..interventions.anchored import aligned_tail, split_paths


def expanded_suffix(context, suffix, needed):
    """Match an increase in token count with whole-word splits after an untouched ID.

    On the two paths, choose nested subsets of the same common suffix. Minimize the
    rightmost touched position before the number of splits. Choices do not see logits.
    """
    options = [(1, 1), (1, 0) if needed[0] >= needed[1] else (0, 1)]
    states = {(0, 0): (0, ([], []))}
    for idx, token in enumerate(suffix):
        text = context.tok.decode([token], skip_special_tokens=True)
        parts = [piece for c in text for piece in context.encode(c)]
        extra = len(parts) - 1
        split = (
            idx > 0
            and extra > 0
            and all("\u3400" <= c <= "\u9fff" for c in text)
            and context.tok.decode(parts, skip_special_tokens=True) == text
        )
        update = {}
        for (a, b), (cost, seqs) in states.items():
            for da, db in [(0, 0)] + (options if split else []):
                new = (a + da * extra, b + db * extra)
                if new[0] > needed[0] or new[1] > needed[1]:
                    continue
                expense = cost + int(bool(da + db))
                if new not in update or update[new][0] > expense:
                    update[new] = (
                        expense,
                        (
                            seqs[0] + (parts if da else [token]),
                            seqs[1] + (parts if db else [token]),
                        ),
                    )
        states = update
        if needed in states:
            left, right = states[needed][1]
            return [left + suffix[idx + 1 :], right + suffix[idx + 1 :]], idx + 1


def matched_paths(context, pair):
    """Retain the original adjacent word or split it. Always score to the same EOS."""
    i, j, source, other = pair
    a, b = context.encode(other), context.encode(source)
    eos = context.tok.eos_token_id
    start, pa, pb, _, _ = aligned_tail(a, b, eos, 6)
    raw = [a + [eos], b + [eos]]
    result = dict(
        atomic=all(len(context.encode(c)) == 1 for c in other[i:j] + source[i:j]),
        native_lengths=[pa - start, pb - start],
        start=start,
        delta=pb - pa,
    )
    if pb == pa:
        return result, None
    alt = split_paths(context, a, b, start, pa, pb, raw)
    if not alt or alt[2][0] != alt[2][1]:
        return result, None
    local, offset, _ = alt
    needed = tuple(len(t) - len(r) for t, r in zip(local, raw, strict=True))
    if min(needed) < 0:
        return result, None
    match = expanded_suffix(context, a[pa:], needed)
    if not match:
        return result, None
    replacement, depth = match
    remote = [a[:pa] + replacement[0] + [eos], b[:pb] + replacement[1] + [eos]]
    symmetric = [
        a[:pa] + replacement[int(needed[1] > needed[0])] + [eos],
        b[:pb] + replacement[int(needed[1] > needed[0])] + [eos],
    ]
    for paths in (raw, local, remote, symmetric):
        if [context.tok.decode(t, skip_special_tokens=True) for t in paths] != [other, source]:
            raise ValueError("A shifted split changed the original transcription")
    if [len(t) for t in local] != [len(t) for t in remote]:
        raise ValueError("The number of autoregressive steps was not matched")
    if remote[0][: pa + 1] != raw[0][: pa + 1] or remote[1][: pb + 1] != raw[1][: pb + 1]:
        raise ValueError("A shifted split touched the immediate anchor")
    result.update(added=needed, offset=offset, depth=depth)
    return result, dict(
        native=(raw, start),
        local=(local, offset),
        remote=(remote, start),
        symmetric=(symmetric, start),
    )


def compare_neighbors(context, pair, views, horizon=6):
    """Freeze each pair of strings across all images and use the identical right anchor."""
    from ..interventions.focus_replay import paired

    eos = context.tok.eos_token_id
    a, b = context.encode(pair[3]), context.encode(pair[2])
    start, j, k, end, tail = aligned_tail(a, b, eos, horizon)
    paths = [(a + [eos])[:end], b[:start] + tail]
    alt = split_paths(context, a, b, start, j, k, paths)
    if alt is None:
        raise ValueError("Cannot preserve the strings")
    split, offset, _ = alt
    same_query = (
        context.tok.decode(a[:start], skip_special_tokens=True) == pair[2][: pair[0]]
        and start == offset
    )
    visual = context.visual(context.prepare(views, "text"))
    values = dict(same_query=same_query)
    for key, choices, pos in [("native", paths, start), ("split", split, offset)]:
        if key == "split" and choices == paths:
            values[key] = values["native"]
            continue
        full, first = paired(context, visual, choices, pos)
        values[key] = dict(full=full, first=first)
    return values


def triple_boxes(pair, read, centers, size):
    """Keep the two neighbouring characters unchanged and the three boxes disjoint."""
    from ..metrics.faithful import locate

    i, j, s, t = pair
    if i < 1 or j >= len(s) or len(read) != len(centers) or j != i + 1:
        return
    where = locate((i - 1, j + 1, s, t), read)
    if not where:
        return
    begin, end = where
    if read[begin] != s[i - 1] or read[end - 1] != s[j]:
        return
    w, h = size
    pts = [round(v * w) for v in centers[begin:end]]
    step = min(pts[1] - pts[0], pts[2] - pts[1], w / len(centers))
    if step < max(4, 0.35 * w / len(centers)):
        return
    width = round(0.9 * step)
    regions = []
    for x in pts:
        left = x - width // 2
        if left < 0 or left + width > w:
            return
        regions.append((left, 0, left + width, h))
    return regions


def blurred_triple(image, boxes):
    from PIL import ImageFilter

    views = [image]
    for region in boxes:
        alt = image.copy()
        alt.paste(image.crop(region).filter(ImageFilter.GaussianBlur(0.17 * image.height)), region)
        views.append(alt)
    return views
