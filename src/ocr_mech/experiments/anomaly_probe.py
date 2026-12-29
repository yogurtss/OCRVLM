"""Can the synthetic mechanism distinguish readings in natural handwriting?

Labels define only the two teacher-forced strings and the probe location. No result or
intermediate from this module is used in a decoding method.
"""

from __future__ import annotations

import torch

from ..adapters.ctc import path_log_probs
from ..interventions.anchored import aligned_tail, split_paths
from ..interventions.focus_replay import paired
from ..interventions.line_evidence import align_frames, perturb
from ..interventions.partition import glyph_width
from ..metrics.faithful import locate
from ..tracing.query_edges import block_edges
from .line_probe import matched_window

# The previous discovery experiment chose these heads before this natural-data probe.
PRIOR = (0, 4, 5, 10)
VISUAL = (4, 12, 13)


def boxes(image, pair, ctc, read, prob):
    i, j, source, _ = pair
    pad = ctc.processor.pad_size["width"]
    width = ctc.processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, width / pad))
    aligned = locate(pair, read)
    if aligned and len(centers) == len(read):
        left, right = aligned
        center = (centers[left] + centers[right - 1]) / 2
        n = len(read)
        method = "ctc"
    else:
        widths = list(map(glyph_width, source))
        n = sum(widths)
        center = (sum(widths[:i]) + 0.5 * sum(widths[i:j])) / n
        method = "width"
    views = perturb(image, center, (1.4 + j - i) * image.width / n)
    if not views:
        return None
    images, near, far = views
    ink = matched_window(image, near)
    ratio = None
    if ink is not None:
        images[2], far, ratio = ink
    return images, dict(near=near, far=far, locator=method, ink_ratio=ratio)


def image_columns(indices, height, width, box, pixels):
    """Select equal numbers of merged patch columns in both image conditions."""
    if len(indices) != height * width:
        raise ValueError("Merged grid does not match the image tokens")
    n = max(1, round((box[2] - box[0]) * width / pixels))
    center = (box[0] + box[2]) * width / (2 * pixels)
    start = max(0, min(width - n, round(center - n / 2)))
    return [indices[r * width + c] for r in range(height) for c in range(start, start + n)]


def interventions(context, batch, info, width, prompt, query):
    indices = (
        (batch["input_ids"][0] == context.model.config.image_token_id).nonzero().flatten().tolist()
    )
    _, h, w = batch["image_grid_thw"][0].tolist()
    merge = context.proc.image_processor.merge_size
    near, far = [
        image_columns(indices, h // merge, w // merge, info[k], width) for k in ("near", "far")
    ]
    if len(near) != len(far):
        raise ValueError("Inconsistent token coverage")
    n = context.lm.layers[13].self_attn.num_heads
    remaining = [i for i in range(n) if i not in PRIOR]
    if len(remaining) != 3 * len(PRIOR):
        raise ValueError("Expected the two Paddle 16-head checkpoints for the fixed controls")
    hist = list(range(prompt, query + 1))
    # The first three rows use distinct real pixel inputs. Every other row
    # reuses the unmodified image and the same teacher-forced paths.
    conditions = {
        "intact": None,
        "near": None,
        "far": None,
        "late_target": (13, PRIOR, near),
        "late_remote": (13, PRIOR, far),
        "late_prefix": (13, PRIOR, hist),
        "early_target": (12, VISUAL, near),
        "early_remote": (12, VISUAL, far),
        "early_prefix": (12, VISUAL, hist),
    }
    for index in range(3):
        conditions[f"control{index}"] = (13, remaining[4 * index : 4 * index + 4], near)
    layout = {
        l: [v[1:] if v and v[0] == l else None for v in conditions.values()] for l in (12, 13)
    }
    return list(conditions), layout, len(near), len(set(near) & set(far))


def score_paths(context, batch, emb, pos, info, width, paths, start):
    query = emb.size(1) - 1 + start
    names, layout, coverage, overlap = interventions(
        context, batch, info, width, emb.size(1), query
    )
    repeats = torch.tensor([0, 1, 2] + [0] * (len(names) - 3), device=emb.device)
    all_views = (emb.index_select(0, repeats), pos.index_select(-2, repeats))
    with block_edges(context.lm.layers, query, layout):
        full, first = paired(context, all_views, paths, start)
    return dict(
        first=dict(zip(names, first, strict=True)),
        full=dict(zip(names, full, strict=True)),
        start=start,
        coverage=coverage,
        overlap=overlap,
    )


@torch.inference_mode()
def compare(context, ctc, image, pair, horizon=6):
    i, j, source, alternative = pair
    a, b = context.encode(alternative), context.encode(source)
    if any(
        context.tok.decode(x, skip_special_tokens=True) != s
        for x, s in [(a, alternative), (b, source)]
    ):
        return {"skip": "encoding"}
    eos = context.tok.eos_token_id
    start, pa, pb, end, tail = aligned_tail(a, b, eos, horizon)
    paths = [(a + [eos])[:end], b[:start] + tail]
    read, prob = ctc.read(image)
    views = boxes(image, pair, ctc, read, prob)
    if views is None:
        return {"skip": "window"}
    images, info = views
    ctc_gaps = []
    for pr in [prob] + [v for _, v in ctc.read_bands(images[1:])]:
        scores = path_log_probs(pr, ctc.alphabet, [source, alternative])
        x, y = scores[source], scores[alternative]
        ctc_gaps.append(x - y if None not in (x, y) else None)
    batch = context.prepare(images, "text")
    emb, pos = context.visual(batch)
    scores = score_paths(context, batch, emb, pos, info, image.width, paths, start)
    alternate = split_paths(context, a, b, start, pa, pb, paths)
    split = None
    if alternate is not None:
        changed, offset, lengths = alternate
        split_scores = (
            scores
            if changed == paths
            else score_paths(context, batch, emb, pos, info, image.width, changed, offset)
        )
        split = dict(**split_scores, changed=changed != paths, lengths=lengths)
    info.update(
        **scores,
        split=split,
        ctc=dict(zip(["intact", "near", "far"], ctc_gaps, strict=True)),
        prior_bpe=pa - start,
        source_bpe=pb - start,
        pos=i,
        size=j - i,
    )
    return info
