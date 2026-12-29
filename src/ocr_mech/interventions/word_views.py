"""Read a known word region after interrupting the surrounding letter sequence."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image

VIEWS = ("padded", "gap", "reverse", "left", "right", "spaced")


def ink_and_background(image):
    pixels = np.asarray(image.convert("RGB"))
    gray = np.asarray(image.convert("L"), dtype=float)
    if np.median(gray) < 128:
        gray = 255 - gray
    ink = np.maximum(0, np.percentile(gray, 85) - gray - 15)
    color = tuple(map(int, np.median(pixels.reshape(-1, 3), axis=0)))
    return ink, color


def slot(ink, position, tolerance):
    """Favor low crossing mass between adjacent columns. Never remove a source column."""
    w = ink.shape[1]
    if w < 2:
        raise ValueError("No interior cut")
    cuts = np.arange(1, w)
    cross = np.minimum(ink[:, 1:], ink[:, :-1]).sum(0)
    mass = (ink[:, 1:] + ink[:, :-1]).sum(0) / 2
    travel = np.abs(cuts - position)
    allowed = travel <= max(1, tolerance)
    if not np.any(allowed):
        return int(np.clip(round(position), 1, w - 1))
    cost = (cross + 0.1 * mass) / max(1, mass.max()) + 0.06 * travel / max(tolerance, 1)
    return int(cuts[np.argmin(np.where(allowed, cost, np.inf))])


def word_views(image):
    """Keep the renderer, canvas size and palette fixed across six word permutations."""
    w, h = image.size
    if min(w, h) < 2:
        raise ValueError("Tiny word box")
    raw = image.convert("RGB")
    ink, bg = ink_and_background(image)
    gap = max(3, round(0.8 * h))
    middle = slot(ink, 0.5 * w, 0.24 * w)
    split = [0, *sorted(set(slot(ink, w * p, 0.10 * w) for p in (0.25, 0.5, 0.75))), w]

    def compose(parts):
        out = Image.new("RGB", (w + gap, h), bg)
        for a, b, x in parts:
            out.paste(raw.crop((a, 0, b, h)), (x, 0))
        return out

    left = (0, middle, 0)
    right = (middle, w, middle + gap)
    parts = [
        (a, b, a + round(i * gap / (len(split) - 2)))
        for i, (a, b) in enumerate(zip(split[:-1], split[1:], strict=True))
    ]
    styles = [
        [(0, w, gap // 2)],
        [left, right],
        [(middle, w, 0), (0, middle, w - middle + gap)],
        [left],
        [right],
        parts,
    ]
    return dict(zip(VIEWS, [compose(p) for p in styles], strict=True)), dict(
        middle=middle,
        split=split,
        gap=gap,
        background=list(bg),
    )


def compact(text):
    return "".join(text.split())


def proposals(readings):
    """Return literal and reconstructed words. Unsupported transformations abstain."""
    base = compact(readings["raw"]["pred"])
    out = {"raw": base}

    def complete(key):
        v = readings[key]
        return not v["truncated"] and v["pred"].strip() and "�" not in v["pred"]

    for name in ("padded", "gap", "spaced"):
        if complete(name):
            out[name] = compact(readings[name]["pred"])
    if complete("left") and complete("right"):
        out["parts"] = compact(readings["left"]["pred"] + readings["right"]["pred"])
    pieces = readings["reverse"]["pred"].split()
    if complete("reverse") and len(pieces) == 2:
        out["reverse"] = pieces[1] + pieces[0]
    return out


def one_edit(base, candidate):
    if not base or len(base) != len(candidate):
        return None
    differences = [i for i, (a, b) in enumerate(zip(base, candidate, strict=True)) if a != b]
    if len(differences) != 1:
        return None
    i = differences[0]
    return (
        i
        if base[i].isascii()
        and candidate[i].isascii()
        and base[i].isalpha()
        and candidate[i].isalpha()
        else None
    )


def options(entries):
    """Baselines and one-letter proposals without scoring against the known transcription."""
    raw = entries["raw"]
    systems = {"raw": raw}
    for k in ("padded", "gap", "spaced", "parts", "reverse"):
        systems[k] = entries.get(k, raw)
    freqs = Counter(entries.values())
    most = freqs.most_common()
    leader = most[0][0]
    winner = leader if len(most) > 1 and most[0][1] > most[1][1] else raw
    systems["majority"] = winner
    systems["single_vote"] = winner if one_edit(raw, winner) is not None else raw
    return systems


def pool(readings, auxiliary=None):
    """Family of candidate sets. Record if the external word reader was needed."""
    native = proposals(readings)
    base = native["raw"]
    out = options(native)
    if auxiliary is not None:
        extra = proposals(auxiliary)
        out["ctc"] = extra["raw"]
        out["ctc_vote"] = options(extra)["majority"]
        if one_edit(base, out["ctc"]) is not None:
            out["ctc_single"] = out["ctc"]
        else:
            out["ctc_single"] = base
    return out
