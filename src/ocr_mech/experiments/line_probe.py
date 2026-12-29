"""Perturb the same amount of ink space near an edit and far from it, after prediction."""

from __future__ import annotations

import numpy as np
import torch
from PIL import ImageFilter

from ..adapters.ctc import path_log_probs
from ..interventions.anchored import aligned_tail
from ..interventions.line_evidence import align_frames, disagreements, perturb


def matched_window(image, near):
    """Select the disjoint strip closest in ink mass, excluding near-neighbours."""
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    h, w = gray.shape
    width = near[2] - near[0]
    ink = np.maximum(np.percentile(gray, 90) - gray, 0)
    summed = np.cumsum(np.r_[0.0, ink.sum(axis=0)])
    mass = summed[width:] - summed[:-width]
    target = mass[near[0]]
    starts = np.flatnonzero(abs(np.arange(len(mass)) - near[0]) >= max(width, 0.25 * w))
    if not starts.size or target <= 0:
        return
    left = int(starts[np.argmin(abs(mass[starts] - target))])
    box = (left, 0, left + width, h)
    masked = image.copy()
    masked.paste(image.crop(box).filter(ImageFilter.GaussianBlur(max(1.0, 0.17 * h))), box)
    return masked, box, float(mass[left] / target)


@torch.inference_mode()
def probe(context, ctc, image, base, record, horizon, *, match_ink=False):
    """Record both readers' changes on original, near and displaced views. No labels."""
    reading, prob = ctc.read(image)
    if reading != record["line_read"]:
        raise ValueError("Greedy CTC output changed since the comparison")
    pad = ctc.processor.pad_size["width"]
    width = ctc.processor.get_target_size([(image.height, image.width)]).width
    centers = align_frames(prob, min(1.0, width / pad))
    result = []
    for i, j, n in disagreements(base, reading):
        pred = base[:i] + reading[j : j + n] + base[i + n :]
        edit = next((e for e in record["edits"] if e["pred"] == pred), None)
        if edit is None or len(centers) != len(reading):
            continue
        center = (centers[j] + centers[j + n - 1]) * 0.5
        views = perturb(image, center, (1.4 + n) * image.width / len(centers))
        if views is None:
            continue
        images, near, far = views
        ratio = None
        if match_ink:
            control = matched_window(image, near)
            if control is None:
                continue
            images[2], far, ratio = control
        visual = context.visual(context.prepare(images, "text"))
        ids, alt = context.encode(base), context.encode(pred)
        eos = context.tok.eos_token_id
        p, _, _, end, tail = aligned_tail(ids, alt, eos, horizon)
        initial, _ = context.forced(visual, (ids + [eos])[:end], p)
        changed, _ = context.forced(visual, alt[:p] + tail, p)
        ctc_scores = []
        for _, probs in ctc.read_bands(images):
            scores = path_log_probs(probs, ctc.alphabet, [base, pred])
            a, b = scores[base], scores[pred]
            ctc_scores.append(b - a if None not in (a, b) else None)
        result.append(
            dict(
                pos=i,
                pred=pred,
                accepted=pred == record["pred"],
                near=near,
                far=far,
                ink_ratio=ratio,
                vlm=(changed - initial).tolist(),
                ctc=ctc_scores,
            )
        )
    return result
