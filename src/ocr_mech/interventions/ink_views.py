"""Image-only controls for printed text. Never inspect a transcript or target box."""

import numpy as np
from PIL import Image

VIEWS = ("native", "otsu", "gray3", "rgb3", "bgr3")


def otsu(gray):
    """Partition an unsigned grayscale histogram, leaving uniform images untouched."""
    if gray.dtype != np.uint8 or gray.ndim != 2 or not gray.size:
        raise ValueError("Expected a nonempty 8-bit grayscale image")
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    if np.count_nonzero(hist) < 2:
        return gray.copy()
    p = hist / hist.sum()
    left = p.cumsum()
    mean = (p * np.arange(256)).cumsum()
    valid = (left > 0) & (left < 1 - 1e-12)
    score = np.zeros_like(left)
    score[valid] = (mean[-1] * left[valid] - mean[valid]) ** 2 / (left[valid] * (1 - left[valid]))
    return np.where(gray <= score.argmax(), 0, 255).astype(np.uint8)


def transform(image, name):
    if name not in VIEWS:
        raise ValueError(f"Unknown input transformation {name}")
    rgb = image.convert("RGB")
    if name == "native":
        return rgb
    pixels = np.asarray(rgb)
    if name in ("otsu", "gray3"):
        gray = ((pixels.sum(axis=2, dtype=np.uint16) + 1) // 3).astype(np.uint8)
        if name == "otsu":
            return Image.fromarray(otsu(gray)).convert("RGB")
        pixels = np.repeat(gray[..., None], 3, axis=2)
    elif name == "bgr3":
        pixels = pixels[..., ::-1]
    # Equal dimensions and interpolation for the three high-resolution views.
    # On achromatic scans their output must be identical.
    w, h = rgb.size
    stripes = Image.fromarray(pixels.reshape(h, 3 * w))
    return stripes.resize((3 * w, 3 * h), Image.Resampling.BICUBIC).convert("RGB")
