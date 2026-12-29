"""Image evidence for proposed spelling changes. No language probabilities or labels."""

from __future__ import annotations

import re
from statistics import median

import numpy as np

from ..data.glyph_strips import StripBank, between_words, sample
from ..interventions.glyph_paths import alternatives
from . import registered_edit, word_fit, word_residual

WORD = re.compile(r"[A-Za-z][a-z]{3,21}[.,;:!?]?")


def edges(ink):
    """Directional finite differences at one pixel, retaining the three subpixel phases."""
    dy = ink[1:] - ink[:-1]
    dx = ink[:, 3:] - ink[:, :-3]
    return word_fit.unit(np.concatenate((dx.ravel(), dy.ravel())))


def compare(ink, previous, candidate):
    target = word_fit.unit(ink.ravel())
    fit = registered_edit.contrast(target, previous, candidate)
    # Use the same pose as the ink comparison, including for the stroke gradients.
    old = previous[(previous @ target).argmax()]
    new = candidate[(candidate @ target).argmax()]
    d = edges(ink)
    before = d @ edges(old.reshape(ink.shape))
    after = d @ edges(new.reshape(ink.shape))
    detail = word_residual.projection(target, old, new, ink.shape)
    return {
        "ink": fit["best"],
        "ink_gain": fit["gain"],
        "same_width": fit["width_gain"],
        "edge": float(after),
        "edge_gain": float(after - before),
        "beta": detail["beta"],
        "robust": bool(word_residual.strong(detail, "all")),
    }


class GlyphReader:
    """Locate words with ordered interval matching, then read all spans of each word."""

    def __init__(self, fonts):
        self.words = registered_edit.Registered(fonts)
        self.banks = [StripBank(p) for p in fonts]

    def _word(self, pixels, match, box, layout, scale):
        left, top, right, bottom, base = box
        em, size, face = layout["em"], layout["size"], layout["face"]
        token = match[0]
        if (
            right - left < 6
            or bottom - top < 3
            or right - left > 20 * em
            or not WORD.fullmatch(token)
        ):
            return None
        strip = sample(pixels, box, em, size)
        original, opts = alternatives(self.banks[face].costs(strip), token)
        rate = original.cost / len(token)
        if not np.isfinite(rate):
            return None
        width = self.words.align.banks[face].advances
        error = (right - left + 0.045 * scale) / scale - width(token)
        readings = []
        ink = (
            1.0 - pixels[top:bottom, left:right].astype(np.float32).reshape(bottom - top, -1) / 255
        )
        font = self.words.fonts[face]

        def render(word):
            stencil = self.words.render(font, word)
            return registered_edit.views(stencil, em, base - top, size, ink.shape)

        previous = None
        for option in opts:
            gain = original.cost - option.cost
            if gain < -0.012:
                break
            if not WORD.fullmatch(option.word):
                continue
            if previous is None:
                previous = render(token)
            evidence = compare(ink, previous, render(option.word))
            readings.append(
                {
                    "new": option.word,
                    "action": option.action,
                    "at": option.index,
                    "gain": gain,
                    "cost": option.cost / len(option.word),
                    "width_error": abs(error + width(token) - width(option.word)),
                    **evidence,
                }
            )
        return {
            "start": match.start(),
            "word": token,
            "box": list(box[:4]),
            "width_error": abs(error),
            "cost": rate,
            "options": readings,
        }

    def inspect(self, image, text):
        pixels = np.asarray(image.convert("RGB"))
        layout = self.words.align.estimate(pixels, text)
        if layout is None:
            return {"layout": None, "words": []}
        details, _, pairs = layout
        advance = self.words.align.banks[details["face"]].advances
        sizes = [
            (r - l) / (advance(m[0]) - 0.045)
            for m, (l, _, r, _, _) in pairs
            if WORD.fullmatch(m[0])
        ]
        if not sizes:
            return {"layout": details, "words": []}
        scale = float(median(sizes))
        words = [
            v for m, box in pairs if (v := self._word(pixels, m, box, details, scale)) is not None
        ]
        for m, box in between_words(pixels, text, pairs, details["em"]):
            extra = self._word(pixels, m, box, details, scale)
            if extra is not None:
                words.append(dict(extra, recovered=True))
        words.sort(key=lambda w: w["start"])
        return {"layout": details, "scale": scale, "words": words}
