"""Identify adjacent physical crops using only shared ink. Never used at inference."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import hypot

import numpy as np


def neighbors(index, size, excluded, radius=12):
    if not 0 <= index < size or index // 80 in excluded:
        raise ValueError("Cannot use a reserved row as a registration target")
    return [
        i
        for i in range(max(0, index - radius), min(size, index + radius + 1))
        if i != index and i // 80 not in excluded
    ]


def shared_cosine(source, target, transform):
    import cv2

    size = target.shape[1], target.shape[0]
    warped = cv2.warpAffine(source, transform, size, borderValue=255)
    mask = cv2.warpAffine(np.ones_like(source), transform, size) > 0
    a, b = 255.0 - target[mask], 255.0 - warped[mask]
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / norm) if norm else 0.0


def match(source, target):
    """Find the transform from a donor into the target image, with a shifted control."""
    import cv2

    image, points, description = source
    other, target_points, target_description = target
    if description is None or target_description is None or len(target_description) < 2:
        return None
    selected = [
        a
        for a, b in cv2.BFMatcher().knnMatch(description, target_description, k=2)
        if a.distance < 0.7 * b.distance
    ]
    if len(selected) < 10:
        return None
    x = points[[m.queryIdx for m in selected]]
    y = target_points[[m.trainIdx for m in selected]]
    affine, inliers = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=2.0)
    if affine is None or inliers.sum() < 10:
        return None
    span = float(np.ptp(y[inliers.ravel() > 0, 0])) / other.shape[1]
    scale = hypot(*affine[0, :2])
    if not (0.5 <= scale <= 2 and span >= 0.15 and abs(affine[0, 1]) <= scale * 0.02):
        return None
    center = affine @ np.array([image.shape[1] / 2, image.shape[0] / 2, 1])
    dy = float(center[1]) / other.shape[0] - 0.5
    if abs(dy) < 0.25:
        return None
    score = shared_cosine(image, other, affine)
    if score < 0.95:
        return None
    shifted = affine.copy()
    shifted[0, 2] += 12
    return dict(
        affine=affine.tolist(),
        dy=dy,
        inliers=int(inliers.sum()),
        span=span,
        cosine=score,
        shifted=shared_cosine(image, other, shifted),
    )


def select(index, candidates, features):
    """On each side keep the closest registered crop and one unmatched control."""
    by_side = defaultdict(list)
    failures = []
    target = features(index)
    for i in candidates:
        found = match(features(i), target)
        if found is None:
            failures.append(i)
        else:
            by_side["above" if found["dy"] < 0 else "below"].append(dict(found, donor=i))
    links = {}
    for side, values in sorted(by_side.items()):
        best = min(values, key=lambda r: (abs(r["dy"]), r["donor"]))
        gap = abs(best["donor"] - index)
        if failures:
            best["control"] = min(failures, key=lambda i: (abs(abs(i - index) - gap), i))
        links[side] = best
    return links


def register(path, indices, exclusions):
    """Load only image bytes, caching descriptors for the moving search window."""
    import cv2
    import pyarrow.parquet as pq

    cv2.setNumThreads(1)
    cv2.setRNGSeed(20261227)
    detector = cv2.SIFT_create(nfeatures=400)
    table = pq.ParquetFile(path)
    size = table.metadata.num_rows
    windows = {i: neighbors(i, size, exclusions) for i in indices}
    needed = set(windows) | {j for window in windows.values() for j in window}
    raw, start = {}, 0
    for batch in table.iter_batches(batch_size=128, columns=["image.bytes"]):
        for i in range(start, start + len(batch)):
            if i in needed:
                raw[i] = batch.column(0)[i - start].as_py()["bytes"]
        start += len(batch)

    @lru_cache(maxsize=40)
    def features(i):
        image = cv2.imdecode(np.frombuffer(raw[i], np.uint8), cv2.IMREAD_GRAYSCALE)
        kp, values = detector.detectAndCompute(image, None)
        return image, np.asarray([p.pt for p in kp], dtype=np.float32), values

    for i in sorted(indices):
        yield i, select(i, windows[i], features)
