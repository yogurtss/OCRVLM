"""Match character edits against both monotone image paths and autoregressive anchors."""

from __future__ import annotations

import torch
from PIL import ImageFilter

from ..adapters.ctc import path_log_probs
from ..metrics.behavior import edit_grid
from .anchored import aligned_tail, split_paths
from .partition import eligible


def align_frames(prob, valid_fraction):
    """Approximate a character centre by the midpoint of its non-blank greedy run."""
    labels, counts = prob.argmax(-1).unique_consecutive(return_counts=True)
    frame = 0
    centers = []
    for symbol, count in zip(labels.tolist(), counts.tolist(), strict=True):
        if symbol:
            centers.append(min(1.0, (frame + count / 2) / (len(prob) * valid_fraction)))
        frame += count
    return centers


def perturb(image, center, width):
    """Same area and severity. Move the window horizontally to the opposite half."""
    w, h = image.size
    window = min(round(w * 0.4), max(2, round(width)))

    def region(pos):
        left = max(0, min(round(pos * w - window / 2), w - window))
        return (left, 0, left + window, h)

    near = region(center)
    far = region(1.0 if center < 0.5 else 0.0)
    if max(near[0], far[0]) < min(near[2], far[2]):
        return

    def blur(box):
        result = image.copy()
        result.paste(image.crop(box).filter(ImageFilter.GaussianBlur(max(1.0, 0.17 * h))), box)
        return result

    return [image, blur(near), blur(far)], near, far


def disagreements(s, t):
    """Aligned single-character substitutions, collapsing adjacent swaps."""
    m = edit_grid(s, t)
    i, j = len(s), len(t)
    gap = len(s) + len(t) + 2
    pairs = []
    while i or j:
        if i and j and m[i][j] == m[i - 1][j - 1] + (s[i - 1] != t[j - 1]) * (gap - 1):
            if s[i - 1] != t[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and m[i][j] == m[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1
    while pairs:
        i, j = pairs.pop()
        if not s[i].isalnum() or not t[j].isalnum():
            continue
        n = 1
        if pairs and pairs[-1] == (i + 1, j + 1) and s[i : i + 2] == t[j : j + 2][::-1]:
            pairs.pop()
            n = 2
        yield i, j, n


def ctc_edits(original, reading, prob, alphabet):
    """Require support on both suffix/prefix contexts, fixing all other characters."""
    variants = []
    for i, j, n in disagreements(original, reading):
        alt = original[:i] + reading[j : j + n] + original[i + n :]
        reverted = reading[:j] + original[i : i + n] + reading[j + n :]
        variants.append((i, alt, reverted))
    if not variants:
        return []
    values = path_log_probs(
        prob, alphabet, [original, reading] + [s for _, a, b in variants for s in (a, b)]
    )
    edits = []
    for i, alt, reverted in variants:
        if any(values[t] is None for t in (alt, original, reading, reverted)):
            continue
        gains = [values[alt] - values[original], values[reading] - values[reverted]]
        edits.append(dict(pos=i, pred=alt, ctc=gains))
    return sorted(edits, key=lambda e: min(e["ctc"]), reverse=True)


def horizon_scores(logp, divergent):
    """Read four stopping points from the very same conditional probabilities."""
    if not 1 <= divergent <= len(logp):
        raise ValueError("Both alternatives must contain a nonempty divergence")
    return torch.stack((logp[0], logp[:divergent].sum(), logp[: divergent + 1].sum(), logp.sum()))


def anchor_scores(context, visual, base, edits, limit, horizon, *, trace=False):
    """Score an edit and the unchanged continuation up to the same right anchor."""
    eos = context.tok.eos_token_id
    ids = context.encode(base)
    if context.tok.decode(ids, skip_special_tokens=True) != base:
        return []
    requests = []
    valid = []
    for e in edits:
        other = context.encode(e["pred"])
        if len(other) >= limit or context.tok.decode(other, skip_special_tokens=True) != e["pred"]:
            continue
        aligned = aligned_tail(ids, other, eos, horizon)
        if not aligned:
            continue
        i, j, k, end, tail = aligned
        if trace and min(j, k) <= i:
            continue
        requests.extend([(i, (ids + [eos])[:end]), (i, other[:i] + tail)])
        valid.append(dict(e, n_tokens=len(other)))
        if trace:
            valid[-1]["divergent"] = [j - i, k - i]
    if not requests:
        return []
    size = max(len(t) for _, t in requests)
    padded = [t[:-1] + [eos] * (size - len(t)) for _, t in requests]
    batch = context.extend(visual, padded)
    hidden = context.lm(**batch, use_cache=False).last_hidden_state
    offset = visual[0].shape[1] - 1
    values = []
    for row, (i, t) in enumerate(requests):
        states = hidden[row, offset + i : offset + len(t)]
        y = torch.tensor(t[i:], device=hidden.device)
        logp = context.head(states).float().log_softmax(-1)
        scores = logp.gather(1, y[:, None]).flatten()
        if trace:
            values.append(horizon_scores(scores, valid[row // 2]["divergent"][row % 2]))
        else:
            values.append(scores.sum())
    if trace:
        paths = torch.stack(values).view(-1, 2, 4)
        for e, d in zip(valid, (paths[:, 1] - paths[:, 0]).tolist(), strict=True):
            e.update(first=d[0], boundary=d[1], one_more=d[2], lm=d[3])
        return valid
    out = torch.stack(values).view(-1, 2)
    for e, g in zip(valid, (out[:, 1] - out[:, 0]).tolist(), strict=True):
        e["lm"] = g
    return valid


def local_support(ctc, image, prob, base, reading, chosen):
    """Credit the image gap only up to the effect lost when the proposed glyph is blurred.

    Repeat on the displaced window. Only the winning proposal is checked. A failed
    check leaves the original intact, without searching again for an easier edit.
    """
    pad = ctc.processor.pad_size["width"]
    width = ctc.processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, width / pad))
    if len(centers) != len(reading):
        return
    for i, j, n in disagreements(base, reading):
        if i != chosen["pos"]:
            continue
        center = (centers[j] + centers[j + n - 1]) * 0.5
        views = perturb(image, center, (1.4 + n) * image.width / len(centers))
        if not views:
            return
        images, near, far = views
        pred = chosen["pred"]
        gaps = []
        for _, probs in ctc.read_bands(images[1:]):
            scores = path_log_probs(probs, ctc.alphabet, [base, pred])
            if scores[pred] is None or scores[base] is None:
                return
            gaps.append(scores[pred] - scores[base])
        return dict(near=near, far=far, gaps=gaps, pos=i)


def checked_score(edit, check, clip, mode="local"):
    """Offline controls for the same originally selected edit."""
    if not check or edit["pos"] != check["pos"]:
        return float("-inf")
    near, far = check["gaps"]
    raw = edit["ctc"][0]
    if mode == "local":
        bound = min(raw, far) - near
    elif mode == "near":
        bound = raw - near
    elif mode == "displaced":
        bound = raw - far
    elif mode == "difference":
        bound = far - near
    else:
        raise ValueError(mode)
    if bound <= 0:
        return float("-inf")
    return edit["lm"] + min(clip, min(edit["ctc"]), bound)


def select(edits, clip, margin, mode="joint"):
    chosen = None
    threshold = margin
    for edit in edits:
        a = edit["lm"]
        c = min(edit["ctc"])
        if mode == "joint":
            gain = a + min(clip, c)
        elif mode == "ctc":
            gain = c
        elif mode == "lm":
            gain = a
        elif mode == "unbounded":
            gain = a + c
        elif mode == "one_context":
            gain = a + min(clip, edit["ctc"][0])
        else:
            raise ValueError(mode)
        if gain > threshold:
            threshold = gain
            chosen = edit
    return chosen


def unit_score(edit, probe, mode="verified"):
    """One credit from local ink, at most one more for a supported segmentation conflict."""
    native = edit["lm"]
    local = probe["visual"]
    if local is None or local <= 0:
        return -float("inf")
    score = native + local
    if not probe["review"] or mode == "no_split":
        return score
    if mode == "length":
        return score + local
    if mode == "verified":
        return score + min(local, max(0.0, min(probe["first"], probe["whole"])))
    raise ValueError(mode)


def unit_check(context, visual, base, edit, support, horizon, margin):
    """Only pay for resegmentation when it can change the final accept/reject decision."""
    from .focus_replay import paired

    result = dict(visual=None, review=False)
    if not support or support["pos"] != edit["pos"]:
        return result
    near, far = support["gaps"]
    v = min(*edit["ctc"], min(edit["ctc"][0], far) - near)
    result.update(visual=v)
    if v <= 0 or not edit["lm"] + v <= margin < edit["lm"] + 2 * v:
        return result
    a, b = context.encode(base), context.encode(edit["pred"])
    if len(b) <= len(a):
        return result
    eos = context.tok.eos_token_id
    start, j, k, end, tail = aligned_tail(a, b, eos, horizon)
    alternative = split_paths(context, a, b, start, j, k, [(a + [eos])[:end], b[:start] + tail])
    if alternative is None:
        return result
    paths, offset, lengths = alternative
    if lengths[0] != lengths[1]:
        return result
    whole, first = paired(context, visual, paths, offset)
    return dict(
        visual=v,
        review=True,
        whole=whole[0],
        first=first[0],
        native_lengths=[j - start, k - start],
        units=lengths[0],
    )


@torch.inference_mode()
def line_replay(
    context,
    ctc,
    image,
    cached,
    limit,
    *,
    horizon=6,
    max_edits=3,
    clip=5.0,
    margin=0.5,
    local=False,
    units=False,
    trace=False,
):
    original = cached["pred"]
    stats = dict(triggers=0, edits=[], line_read=None)
    if not eligible(image, original) or cached["at_limit"]:
        return original, cached["n_tokens"], stats
    reading, prob = ctc.read(image)
    stats["line_read"] = reading
    edits = ctc_edits(original, reading, prob, ctc.alphabet)[:max_edits]
    if edits:
        visual = context.visual(context.prepare([image], "text"))
        stats["edits"] = anchor_scores(
            context, visual, original, edits, limit, horizon, trace=trace
        )
        if units:
            chosen = select(stats["edits"], clip, -float("inf"), "unbounded")
            if chosen and (
                min(chosen["ctc"]) <= 0 or chosen["lm"] + 2 * min(chosen["ctc"]) <= margin
            ):
                chosen = None
        elif clip is None:
            if local:
                raise ValueError("Unclipped fusion is a standalone decision rule")
            chosen = select(stats["edits"], None, margin, "unbounded")
        else:
            chosen = select(stats["edits"], clip, margin)
        if chosen and (local or units):
            stats["support"] = local_support(ctc, image, prob, original, reading, chosen)
            if units:
                stats["unit"] = unit_check(
                    context, visual, original, chosen, stats["support"], horizon, margin
                )
                score = unit_score(chosen, stats["unit"])
            else:
                score = checked_score(chosen, stats["support"], clip)
            if score <= margin:
                return original, cached["n_tokens"], dict(stats, reason="location")
        if chosen:
            return chosen["pred"], chosen["n_tokens"], dict(stats, triggers=1)
    return original, cached["n_tokens"], stats
