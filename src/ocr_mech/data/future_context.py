"""Cross a one-cell spelling contrast with two words' disambiguating continuations."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import yaml

from ..config import digest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "configs/datasets/future_context.yaml"
LOCK = SOURCE.with_suffix(".lock.json")
STATES = ("a", "b", "pale_a", "pale_b", "balanced", "hidden")
CONTEXTS = ("a", "b", "other_a", "other_b", "mirror_a", "mirror_b", "isolated")
SIZE = (576, 56)
PREFIX = {"en": "The ", "zh": "这些"}


@dataclass(frozen=True)
class Contrast:
    language: str
    number: int
    words: tuple[str, str]
    endings: tuple[str, str]
    controls: tuple[str, str]

    @property
    def key(self):
        return f"{self.language}_{self.number:02d}"

    @property
    def group(self):
        return f"{self.language}_{self.number // 2:02d}"

    @property
    def targets(self):
        return tuple(PREFIX[self.language] + word for word in self.words)

    @property
    def difference(self):
        diffs = [i for i, (x, y) in enumerate(zip(*self.targets, strict=True)) if x != y]
        if len(diffs) != 1:
            raise ValueError("Each pair must differ in exactly one character")
        return diffs[0]

    def sentence(self, target, suffix):
        separator = " " if self.language == "en" else ""
        return self.targets[target] + separator + self.endings[suffix]


def items(source=SOURCE):
    for lang, examples in yaml.safe_load(source.read_text(encoding="utf8")).items():
        if lang not in PREFIX or not examples or len(examples) % 2:
            raise ValueError("Require an even number of pairs per language")
        seen = set()
        for i, (a, b, s, t) in enumerate(examples):
            if a in seen or b in seen or s == t:
                raise ValueError("Reused lexical item or identical continuation")
            seen.update([a, b])
            case = Contrast(lang, i, (a, b), (s, t), tuple(examples[i ^ 1][2:]))
            _ = case.difference
            yield case


def fonts(english="DejaVuSerif.ttf", chinese="simsun.ttc"):
    return {"en": ImageFont.truetype(english, 24), "zh": ImageFont.truetype(chinese, 24)}


def _write(text, font, width):
    tile = Image.new("L", (width, SIZE[1]), 255)
    left, _, right, bottom = font.getbbox(text, anchor="ls")
    if bottom + 37 > SIZE[1] or right - min(left, 0) > width:
        raise ValueError(f"Text outside the tile {text!r}")
    ImageDraw.Draw(tile).text((-min(left, 0), 37), text, font=font, anchor="ls", fill=0)
    return tile


def render(case, font):
    """Rasterize one fixed-width cell for the disputed character and no reflow anywhere."""
    a, b = case.targets
    i = case.difference
    start = 14
    left = a[:i]
    right = a[i + 1 :]

    def width(s):
        x0, _, x1, _ = font.getbbox(s)
        return int(np.ceil(max(font.getlength(s), x1 - min(0, x0))))

    u = start + width(left)
    v = u + max(width(a[i]), width(b[i]))
    end = v + width(right)
    cut = end + (10 if case.language == "en" else 2)
    origin = Image.new("L", SIZE, 255)
    origin.paste(_write(left, font, u - start), (start, 0))
    if right:
        origin.paste(_write(right, font, end - v), (v, 0))
    xa, xb = [_write(word[i], font, v - u) for word in (a, b)]
    none = Image.new("L", xa.size, 255)
    cells = [
        xa,
        xb,
        Image.blend(none, xa, 0.30),
        Image.blend(none, xb, 0.30),
        Image.blend(xa, xb, 0.50),
        none,
    ]
    extra = SIZE[0] - cut - 10
    continuations = [_write(s, font, extra) for s in (*case.endings, *case.controls)]
    # Mirror only the non-white suffix. All gutter pixels stay in place.
    for x in continuations[:2]:
        bounds = ImageOps.invert(x).getbbox()
        flipped = x.copy()
        flipped.paste(ImageOps.mirror(x.crop(bounds)), bounds)
        continuations.append(flipped)
    continuations.append(Image.new("L", (extra, SIZE[1]), 255))
    result = {}
    for label, cell in zip(STATES, cells, strict=True):
        base = origin.copy()
        base.paste(cell, (u, 0))
        for side, suffix in zip(CONTEXTS, continuations, strict=True):
            im = base.copy()
            im.paste(suffix, (cut, 0))
            result[label, side] = im.convert("RGB")
    return result, dict(cell=[u, v], target_end=end, suffix_start=cut)


def validate(images, geometry):
    u, v = geometry["cell"]
    edge = geometry["suffix_start"]
    a = np.asarray(images["a", "a"])
    b = np.asarray(images["b", "a"])
    if not np.any(a[:, u:v] != b[:, u:v]):
        raise ValueError("No visible difference")
    for (state, side), im in images.items():
        arr = np.asarray(im)
        if (
            not np.array_equal(arr[:, :u], a[:, :u])
            or not np.array_equal(arr[:, v:edge], a[:, v:edge])
            or not np.array_equal(arr[:, :edge], np.asarray(images[state, "a"])[:, :edge])
            or not np.array_equal(arr[:, edge:], np.asarray(images["a", side])[:, edge:])
        ):
            raise ValueError("Unintended visual difference")
    for side in ("a", "b"):
        natural = np.asarray(images["a", side])[:, edge:]
        mirror = np.asarray(images["a", "mirror_" + side])[:, edge:]
        if not np.array_equal(np.sort(natural, axis=1), np.sort(mirror, axis=1)):
            raise ValueError("Mirror does not preserve row-wise intensity")


def fingerprint(images):
    h = sha256()
    for state in STATES:
        for suffix in CONTEXTS:
            h.update(images[state, suffix].tobytes())
    return h.hexdigest()


def manifest(typefaces):
    result = dict(
        source=digest(SOURCE),
        fonts={lang: digest(f.path) for lang, f in typefaces.items()},
        size=list(SIZE),
        states=list(STATES),
        contexts=list(CONTEXTS),
        pairs={},
    )
    for case in items():
        font = typefaces[case.language]
        for c in set("".join((*case.targets, *case.endings, *case.controls))):
            if not c.isspace() and bytes(font.getmask(c)) == bytes(font.getmask(chr(0xFFFF))):
                raise ValueError(f"Unsupported glyph {c}")
        images, info = render(case, font)
        validate(images, info)
        result["pairs"][case.key] = dict(sha256=fingerprint(images), group=case.group, **info)
    return result
