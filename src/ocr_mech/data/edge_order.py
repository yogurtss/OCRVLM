"""Factor the left-right flip into two operations with identical horizontal ink mass."""

import numpy as np
from PIL import Image

from .edge_pairs import HEIGHT, LINE, WIDTH


def order_controls(partial):
    """Cut the lower 3/4 row at three low-ink seams, independently of all transcriptions."""
    if partial.size != (WIDTH, HEIGHT):
        raise ValueError("Unexpected canvas")
    pixels = np.array(partial.convert("RGB"))
    edge = pixels[-3 * LINE // 4 :]
    ink = (255 - edge).sum(axis=(0, 2))
    center = np.arange(WIDTH // 4, WIDTH, WIDTH // 4)
    radius = WIDTH // 24
    seams = []
    for x in center:
        idx = np.arange(x - radius, x + radius + 1)
        best = min(idx, key=lambda j: (ink[j - 1 : j + 1].sum(), abs(x - j)))
        seams.append(int(best))
    chunks = np.split(edge, seams, axis=1)
    views = []
    for parts in (chunks[::-1], [p[:, ::-1] for p in chunks]):
        out = pixels.copy()
        out[-len(edge) :] = np.concatenate(parts, axis=1)
        views.append(Image.fromarray(out))
    return views, seams
