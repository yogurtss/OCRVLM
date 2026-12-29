"""Controls for false deletion with complete lines and registered extensions."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
from PIL import Image, ImageOps

from .edge_pairs import LEVELS, canvases
from .single_reader import eligible


def merge_rows(target, donor, affine):
    """Use donor pixels only outside the target crop. Never overwrite shared ink."""
    import cv2

    base = np.asarray(target.convert("RGB"))
    second = np.asarray(donor.convert("RGB"))
    transform = np.asarray(affine, dtype=np.float64).copy()
    h, w = base.shape[:2]
    corners = (
        np.array(
            [
                (0, 0, 1),
                (donor.width, 0, 1),
                (0, donor.height, 1),
                (donor.width, donor.height, 1),
            ]
        )
        @ transform.T
    )
    origin = np.floor(np.minimum([0, 0], corners.min(axis=0))).astype(int)
    end = np.ceil(np.maximum([w, h], corners.max(axis=0))).astype(int)
    width, height = map(int, end - origin)
    if width > 3 * w or height > 3 * h:
        raise ValueError("Unreasonable extension")
    transform[:, 2] -= origin
    bg = tuple(int(v) for v in np.median(base.reshape(-1, 3), axis=0))
    canvas = cv2.warpAffine(second, transform, (width, height), borderValue=bg)
    x, y = -origin
    canvas[y : y + h, x : x + w] = base
    return Image.fromarray(canvas), (int(x), int(y))


def choose_links(links, labels):
    """One accurately registered pair per file block. No threshold uses predicted text."""
    chosen = {}
    for idx, items in sorted(links.items()):
        for side, match in items.items():
            j = match["donor"]
            if idx // 80 != j // 80 or not (eligible(labels[idx]) and eligible(labels[j])):
                continue
            if not 0.35 <= abs(match["dy"]) <= 1.0:
                continue
            if match["cosine"] < 0.98 or match["span"] < 0.5:
                continue
            priority = sha256(f"extend/20261227/{idx}/{side}/{j}".encode()).hexdigest()
            item = (priority, idx, side)
            chosen[idx // 80] = min(chosen.get(idx // 80, item), item)
    return [(chosen[b][1], chosen[b][2]) for b in sorted(chosen)]


def synthetic_pair(target, donor):
    """Repeat the existing intervention and challenge the edge cue with post-crop padding."""
    views = dict(zip(LEVELS, canvases(target, donor), strict=True))
    out = {k: views[k] for k in ("half", "three_quarters", "full")}
    for key in ("three_quarters", "full"):
        out[key + "_pad"] = ImageOps.expand(views[key], border=(0, 8), fill="white")
    return out


def save_pair(root, key, group, level, im, first, second, *, complete, info):
    sid = f"{key}_{level}"
    path = root / "double_rows/crops" / (sid + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return dict(
        sample_id=sid,
        source="casia_pair",
        task="text",
        tier=level,
        split="test",
        prompt="OCR:",
        lang="zh",
        spans=[],
        group_id=group,
        quadrant="Q3_degraded_normal",
        gt=first + ("\n" + second if complete else ""),
        image=str(path.relative_to(root)),
        pixel_sha256=sha256(im.convert("RGB").tobytes()).hexdigest(),
        meta=dict(first=first, second=second, complete=complete, **info),
    )
