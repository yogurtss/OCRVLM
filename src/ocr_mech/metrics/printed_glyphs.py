"""Compare two proposed glyphs at the same location using agreed printed characters."""

from functools import lru_cache
from itertools import product
from pathlib import Path
from unicodedata import east_asian_width

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates


SIDE = 20
# Relative to a nominal fullwidth character. Select one transform, shared by all glyphs.
SEARCH = tuple(product(
    (1., .92, 1.08, .84), (0., -.1, .1, -.2, .2, -.3, .3),
    (0., -.075, .075, -.15, .15), (1., .97, 1.03),
))
METHODS = ("copy", "anchored_copy", "unregistered", "coarse", "registered", "native",
           "shifted", "guarded", "relative")


def han(c):
    return "\u4e00" <= c <= "\u9fff"


def proposals(text, lines):
    """No edit distance alignment. Every non-whitespace character must have a peer."""
    addr = [i for i, c in enumerate(text) if not c.isspace()]
    decoded = ["".join(line["text"].split()) for line in lines]
    if len(addr) != sum(map(len, decoded)):
        return
    start = 0
    for line, chars in zip(lines, decoded, strict=True):
        region = addr[start:start+len(chars)]
        source = "".join(text[k] for k in region)
        start += len(chars)
        for j, (a, b) in enumerate(zip(source, chars, strict=True)):
            if han(a) and han(b) and a != b:
                yield dict(pos=region[j], old=a, new=b, index=j, rect=line["rect"],
                           source=source, other=chars)


def anchors(item):
    """Use a monospaced line and require several common characters around the dispute."""
    left, top, right, bottom = item["rect"]
    text, other = item["source"], item["other"]
    if not text or not all(east_asian_width(c) in "WF" for c in text + other):
        return []
    pitch = (right-left)/len(text)
    if pitch < 12 or not .65*pitch <= bottom-top <= 1.45*pitch:
        return []
    j = item["index"]
    # Leave a full unused cell on both sides of a disagreement.
    bad = [i for i, c in enumerate(text) if c != other[i]]
    near = [i for i, c in enumerate(text) if han(c) and abs(i-j) <= 6
            and all(abs(i-k) >= 2 for k in bad)]
    if len(near) < 4 or not min(near) < j < max(near):
        return []
    closest = sorted(near, key=lambda i: (abs(i-j), i))[:6]
    return closest if min(closest) < j < max(closest) else []


def normalize(values):
    x = values.reshape(*values.shape[:-2], SIDE**2).astype(np.float32)
    x -= x.mean(axis=-1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-6)


class Typeface:
    """One local font face in a fixed square. Preserve each character's bearings."""

    def __init__(self, path, size=64):
        self.path = Path(path)
        self.size = size
        self.font = ImageFont.truetype(str(path), size=size)
        _, top, _, bottom = self.font.getbbox("国")
        self.y = round((size - top - bottom) / 2)
        self.resized = lru_cache(maxsize=8)(lambda h: Typeface(self.path, h))
        self.cache = lru_cache(maxsize=512)(self._draw)
        if np.array_equal(self.cache("国"), self.cache("字")):
            raise ValueError("Font must contain Chinese glyphs")

    def _draw(self, char):
        image = Image.new("L", (self.size, self.size))
        ImageDraw.Draw(image).text((0, self.y), char, fill=255, font=self.font)
        return normalize(np.asarray(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)))

    def render(self, chars):
        return np.stack([self.cache(c) for c in chars])


def patches(ink, item, positions, settings):
    """Sample pixel centers. A two-cell separation excludes the disputed cell from the fit."""
    left, top, right, bottom = item["rect"]
    idx = item["index"]
    pitch = (right - left) / len(item["source"])
    scale, dx, dy, step = np.asarray(settings).T[:, :, None, None, None]
    offsets = np.asarray(positions)[None, :, None, None] - idx
    grid = (np.arange(SIDE) + .5)/SIDE - .5
    x = left + (idx + .5 + dx + offsets*step + grid*scale) * pitch
    y = (top+bottom)/2 + (dy + grid[:, None]*scale) * pitch
    u, v = np.broadcast_arrays(y - .5, x - .5)
    return normalize(map_coordinates(ink, (u, v), order=1, mode="constant", cval=0.))


def pixel_size(ink, item, face, selected, settings):
    """Check rasterization at the estimated size, with the same rounding for both proposals."""
    left, top, right, bottom = item["rect"]
    j = item["index"]
    pitch = (right-left) / len(item["source"])
    scale, dx, dy, step = settings
    size = round(scale * pitch)
    font = face.resized(size)
    x = round(left+(j+.5+dx)*pitch-size/2) + size/2
    y = round((top+bottom)/2+dy*pitch-size/2) + size/2
    trials = tuple(product(
        [size/pitch], [(x+d-left)/pitch-j-.5 for d in (0, -1, 1)],
        [(y+d-(top+bottom)/2)/pitch for d in (0, -1, 1)], [round(step*pitch)/pitch, step],
    ))
    pixels = patches(ink, item, selected, trials)
    templates = font.render([item["source"][i] for i in selected])
    scores = (pixels * templates).sum(-1).mean(-1)
    k = int(scores.argmax())
    aligned = patches(ink, item, (j, j-1, j+1), [trials[k]])[0]
    vectors = font.render([item["old"], item["new"]])
    return aligned @ vectors.T, float(scores[k]), trials[k], size, float(vectors[0] @ vectors[1])


def compare(ink, item, bank):
    """An ineligible comparison defaults to the original. Never refit on either proposal."""
    selected = anchors(item)
    if not selected:
        return None
    if not bank:
        raise ValueError("Supply at least one local typeface")
    chars = [item["source"][i] for i in selected]
    pixels = patches(ink, item, selected, SEARCH)
    scores = np.stack([
        (pixels * face.render(chars)).sum(-1).mean(-1) for face in bank
    ])
    f, z = np.unravel_index(np.argmax(scores), scores.shape)
    x, u, v, q = SEARCH[z]
    steps = tuple(product(
        (x, x-.04, x+.04), (u, u-.05, u+.05, u-.1, u+.1),
        (v, v-.0375, v+.0375), (q, q-.015, q+.015),
    ))
    fine = patches(ink, item, selected, steps)
    refined = np.stack([
        (fine * face.render(chars)).sum(-1).mean(-1) for face in bank
    ])
    h, t = np.unravel_index(np.argmax(refined), refined.shape)
    j = item["index"]
    here = patches(ink, item, (j, j-1, j+1), [steps[t], SEARCH[0], SEARCH[z]])
    names = [item["old"], item["new"]]
    values = here[0] @ bank[h].render(names).T
    coarse = here[2, 0] @ bank[f].render(names).T
    plain = here[1, 0] @ bank[0].render(names).T
    exact, match, setting, size, cosine = pixel_size(ink, item, bank[h], selected, steps[t])
    refit = match > refined[h, t]
    best = exact if refit else values
    fit = match if refit else float(refined[h, t])
    if not refit:
        templates = bank[h].render(names)
        cosine = float(templates[0] @ templates[1])
    margin = best[:, 1] - best[:, 0]
    return dict(font=bank[h].path.name, fit=fit, transform=setting if refit else steps[t],
                size=size if refit else 64, cosine=cosine,
                fine_fit=float(refined[h, t]), fine_new=float(values[0, 1]),
                fine=float(values[0, 1]-values[0, 0]),
                coarse_fit=float(scores[f, z]), coarse_new=float(coarse[1]),
                coarse=float(coarse[1]-coarse[0]),
                reference=float(best[0, 0]), alternative=float(best[0, 1]),
                margin=float(margin[0]), left=float(margin[1]), right=float(margin[2]),
                left_new=float(best[1, 1]),
                plain=float(plain[1]-plain[0]), plain_new=float(plain[1]),
                near=len(chars))


def allowed(method, info):
    """The shifted control scores a neighboring location, keeping the same registration."""
    if method not in METHODS:
        raise ValueError("Unknown decision")
    if method == "copy":
        return True
    if info is None:
        return False
    if method == "anchored_copy":
        return True
    if method == "unregistered":
        return info["plain"] >= .1 and info["plain_new"] >= .58
    if method == "coarse":
        return info["coarse_fit"] >= .55 and info["coarse"] >= .1 and info["coarse_new"] >= .58
    if method == "registered":
        return info["fine_fit"] >= .55 and info["fine"] >= .1 and info["fine_new"] >= .58
    if method == "shifted":
        return info["left"] >= .1 and info["fit"] >= .55 and info["left_new"] >= .58
    minimum = max(.02, .5*(1-info["cosine"])) if method == "relative" else .1
    fits = info["fit"] >= .55 and info["margin"] >= minimum and info["alternative"] >= .58
    return fits and (method == "native" or info["margin"] > max(info["left"], info["right"]))


def examine(image, text, lines, bank):
    ink = 1 - np.asarray(image.convert("L"), dtype=np.float32) / 255
    edits = []
    for item in proposals(text, lines):
        info = compare(ink, item, bank)
        edits.append(dict(pos=item["pos"], old=item["old"], new=item["new"], evidence=info))
    return edits


def apply(text, edits, method, tok, limit):
    out = list(text)
    accepted = []
    for e in edits:
        if allowed(method, e["evidence"]):
            if out[e["pos"]] != e["old"] or not han(e["old"]) or not han(e["new"]):
                raise ValueError("Unaligned Chinese glyph")
            out[e["pos"]] = e["new"]
            accepted.append(e["pos"])
    result = "".join(out)
    if result != text:
        ids = tok.encode(result, add_special_tokens=False)
        if not ids or len(ids) >= limit or tok.decode(ids, skip_special_tokens=True) != result:
            return dict(pred=text, edits=[], refused=True)
    return dict(pred=result, edits=accepted, refused=False)
