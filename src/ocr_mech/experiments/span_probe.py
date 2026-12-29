"""Trace what each first differing token has actually written in a frozen span decision."""

from __future__ import annotations

import math

from ..adapters.ctc import path_log_probs
from ..data.paired_glyphs import merge_kind
from ..interventions.anchored import aligned_tail
from ..interventions.focus_replay import paired
from ..interventions.line_evidence import align_frames, perturb
from ..interventions.span_fusion import lattice, score_paths
from .line_probe import matched_window
from .merge_probe import blurred_triple, compare_neighbors, triple_boxes

STOPS = ("first", "two", "three", "joint", "plus_one", "plus_six", "lm")


def coverage(a, b, i, j, k):
    """Classify endpoints of two complete decoded prefixes relative to the same edit."""
    if "�" in a + b:
        return "partial"
    if len(a) <= i and len(b) <= i and min(j, k) > i:
        return "neither_started"
    if len(a) < j or len(b) < k:
        return "incomplete"
    if len(a) - j != len(b) - k:
        return "unequal_suffix"
    return "same_extent"


def extent(tokenizer, paths, scores, regions, index, edge):
    """Change a single span; all other choices in this context are identical."""
    a, b = edge["a"], edge["b"]
    l, r, s, t = regions[index]
    if a ^ b != 1 << index or a & (1 << index):
        raise ValueError("Expected a single directed change")
    start = l + sum(
        t - s - (r - l) for j, (l, r, s, t) in enumerate(regions[:index]) if a & (1 << j)
    )
    end_a = start + r - l
    end_b = start + t - s
    pivot, u, v, _, _ = aligned_tail(paths[a], paths[b], tokenizer.eos_token_id, 6)
    left, right = [
        tokenizer.decode(paths[m][: pivot + 1], skip_special_tokens=True) for m in (a, b)
    ]

    def gap(x, y):
        return math.fsum(scores[b][pivot:y]) - math.fsum(scores[a][pivot:x])

    def fixed(n):
        return gap(pivot + n, pivot + n)

    if abs(gap(None, None) - edge["lm"]) > 1e-5 or abs(fixed(1) - edge["first"]) > 1e-5:
        raise ValueError("Per-step replay disagrees with the saved frozen decision")
    return dict(
        edge,
        coverage=coverage(left, right, start, end_a, end_b),
        two=fixed(2),
        three=fixed(3),
        joint=gap(u, v),
        plus_one=gap(u + 1, v + 1),
        plus_six=gap(u + 6, v + 6),
        divergent=[u - pivot, v - pivot],
        width=[r - l, t - s],
    )


def chosen(record, stop, margin):
    mask = 0
    for i, edges in enumerate(record.get("measurements", [])):
        if record["content"] & (1 << i) and min(e["ctc"] + e[stop] for e in edges) > margin:
            mask |= 1 << i
    return mask


def target_response(context, ctc, image, centers, region, texts, paths):
    """Compare fixed readings under equal-area near and ink-matched distant blur.

    Use the auxiliary frames only for localization. Neither ground truth nor a
    transformed-image transcription enters the comparison.
    """
    _, _, j, k = region
    if j == k or centers is None:
        return {}
    center = (centers[j] + centers[k - 1]) / 2
    views = perturb(image, center, (1.4 + k - j) * image.width / len(centers))
    if not views:
        return {}
    images, near, _ = views
    control = matched_window(image, near)
    if control is None:
        return {}
    images[2], far, ratio = control
    eos = context.tok.eos_token_id
    pivot = aligned_tail(*paths, eos, 6)[0]
    visual = context.visual(context.prepare(images[1:], "text"))
    full, first = paired(context, visual, [p + [eos] for p in paths], pivot)
    out = dict(
        near=near,
        far=far,
        ink_ratio=ratio,
        first=first[1] - first[0],
        full=full[1] - full[0],
    )
    scores = []
    for _, p in ctc.read_bands(images[1:]):
        results = path_log_probs(p, ctc.alphabet, texts)
        a, b = (results[t] for t in texts)
        if a is None or b is None:
            return out
        scores.append(b - a)
    return dict(out, ctc=scores[1] - scores[0])


def probe(context, ctc, image, base, row, margin, *, targets=False):
    """No transcription label or ground-truth box is provided to this diagnostic."""
    if not row.get("scores"):
        return dict(decisions=dict.fromkeys(STOPS, 0), changes=[], neighbors=[])
    regions = row["regions"]
    readings = lattice(base, row["line_read"], regions)
    paths = [context.encode(s) for s in readings]
    scores = score_paths(context, image, paths)
    edges = [
        [extent(context.tok, paths, scores, regions, i, e) for e in choices]
        for i, choices in enumerate(row["edges"])
    ]
    sensed = dict(content=row["content"], measurements=edges)
    masks = {key: chosen(sensed, key, margin) for key in STOPS}
    if masks["lm"] != row["selected"]:
        raise ValueError("Changed hypothesis")
    changes, neighbors = [], []
    centers = None
    checks = []
    if targets:
        text, prob = ctc.read(image)
        if text != row["line_read"]:
            raise ValueError("Different auxiliary prediction")
        width = ctc.processor.get_target_size([(image.height, image.width)]).width
        centers = align_frames(prob, min(1, width / ctc.processor.pad_size["width"]))
    for i, (l, r, s, t) in enumerate(regions):
        if not row["content"] & (1 << i):
            continue
        toggled = (masks["first"] ^ masks["lm"]) & (1 << i)
        if targets:
            choice = 1 << i
            response = target_response(
                context,
                ctc,
                image,
                centers if len(centers) == len(text) else None,
                regions[i],
                [base, readings[choice]],
                [paths[0], paths[choice]],
            )
            checks.append(
                dict(
                    mask=choice,
                    coverage=edges[i][0]["coverage"],
                    single=r - l == t - s == 1,
                    selected=bool(masks["lm"] & choice),
                    toggled=bool(toggled),
                    **response,
                )
            )
        if toggled:
            # Diagnose the context causing rejection. This subset is outcome-selected.
            failed = "first" if masks["lm"] & (1 << i) else "lm"
            critical = min(edges[i], key=lambda e, failed=failed: e["ctc"] + e[failed])
            changes.append(critical["coverage"])
        if r - l != 1 or t - s != 1:
            continue
        pair = (l, r, readings[1 << i], base)
        kind = merge_kind(context, pair)
        if kind not in {"single", "right", "reverse_right"}:
            continue
        if centers is None:
            text, prob = ctc.read(image)
            if text != row["line_read"]:
                raise ValueError("Different auxiliary prediction")
            width = ctc.processor.get_target_size([(image.height, image.width)]).width
            centers = align_frames(prob, min(1, width / ctc.processor.pad_size["width"]))
        boxes = triple_boxes(pair, text, centers, image.size)
        case = dict(kind=kind, pos=l, accepted=bool(masks["lm"] & (1 << i)), changed=bool(toggled))
        if boxes:
            values = compare_neighbors(context, pair, blurred_triple(image, boxes), horizon=512)
            for stop in ("first", "full"):
                _, left, _, right = values["native"][stop]
                case[stop] = right - left
        neighbors.append(case)
    return dict(
        decisions=masks,
        changes=changes,
        neighbors=neighbors,
        targets=checks,
        all_original=[e[0]["coverage"] for i, e in enumerate(edges) if row["content"] & (1 << i)],
    )
