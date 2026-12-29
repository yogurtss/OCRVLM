"""Separate a glyph contrast from local changes to the appearance of both words."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import print_alignment, registered_edit as prior, word_fit


MAIN = "residual"
DIRECT = "independent"
REFERENCE = "registered"
GUARDS = (MAIN, "raw", "pose", "no_spread", "pixels", "common")
METHODS = (REFERENCE, *GUARDS, "reopen", "loose", DIRECT)


def projection(target, old, new, shape, model="appearance"):
    """Fit the same nuisance directions to both the image and the proposed change."""
    if model not in ("none", "pose", "appearance"):
        raise ValueError("Unknown residual model")
    h, w = shape
    if h < 2 or w < 6 or w % 3:
        raise ValueError("Expected an RGB word image with at least two rows and columns")
    ink, a, b = (np.asarray(x, dtype=np.float64) for x in (target, old, new))
    if any(x.shape != (h*w,) or not np.isfinite(x).all() for x in (ink, a, b)):
        raise ValueError("Invalid samples for paired rendering")
    mid = (a+b)/2
    observed = ink-mid
    direction = (b-a)/2
    rank = 0
    if model != "none":
        layer = mid.reshape(h, w)
        dy, dx = np.gradient(layer)
        y, x = np.indices(shape)
        components = [layer, dx, dy, dx*(x-w/2), dy*(y-h/2)]
        if model == "appearance":
            components.extend([np.hypot(dx, dy), layer**2, np.gradient(dx, axis=1), np.gradient(dy, axis=0)])
        basis = np.column_stack([c.ravel() for c in components])
        terms = np.column_stack((observed, direction))
        weights, _, rank, _ = np.linalg.lstsq(basis, terms, rcond=1e-5)
        observed, direction = (terms-basis@weights).T
    evidence = float(direction @ observed)
    energy = float(direction @ direction)
    coefficient = evidence/(energy+5e-6)
    # Retain dependence among the channels of one input pixel and among adjacent pixels.
    noise = (direction*(observed-coefficient*direction)).reshape(shape)
    return dict(beta=coefficient, signal=evidence, energy=energy, rank=int(rank),
                pixels=float(np.linalg.norm(noise.reshape(-1, 3).sum(axis=1))),
                rows=float(np.linalg.norm(noise.sum(axis=1))),
                columns=float(np.linalg.norm(noise.sum(axis=0))))


def strong(test, policy):
    if policy not in ("all", "none", "pixels"):
        raise ValueError("Unknown spread check")
    if test["beta"] <= 1/3 or test["energy"] < 2.5e-9:
        return False
    if policy == "none":
        return True
    keys = ("pixels",) if policy == "pixels" else ("pixels", "rows", "columns")
    return test["signal"] > max(test[k] for k in keys)


def verify_change(ink, original, candidate, observed, controls):
    """Recreate the previous maximizers before changing the scoring rule."""
    target = word_fit.unit(ink.ravel())
    p, q = original@target, candidate@target
    i, j = int(p.argmax()), int(q.argmax())
    if max(abs(float(p[i])-observed["prior"]), abs(float(q[j])-observed["best"])) > 2e-5:
        raise ValueError("The word, font or observation changed")
    result = dict(main=projection(target, original[i], candidate[j], ink.shape))
    if controls:
        for name in ("none", "pose"):
            result[name] = projection(target, original[i], candidate[j], ink.shape, name)
        product = np.einsum("ij,ij->i", original, candidate)
        z = int(np.argmax((p+q)/np.sqrt(np.maximum(1e-6, 2+2*product))))
        result["common"] = projection(target, original[z], candidate[z], ink.shape)
    return result


def fields(note):
    return note["index"], note["new"]


def observe(image, observations, engine, needed=None, *, controls=False):
    """Read only word regions that contributed to the preceding registration stage."""
    layout = observations["layout"]
    if not layout or not observations["registered"]:
        return []
    selected = None if needed is None else {fields(e) for e in needed}
    by_word = defaultdict(list)
    for note in observations["registered"]:
        if selected is None or fields(note) in selected:
            if prior.accept(note, "positive"):
                by_word[note["start"]].append(note)
    if not by_word:
        return []
    pixels = np.asarray(image.convert("RGB"))
    gray = 1.-pixels.mean(2, dtype=np.float32)/255
    boxes, _ = print_alignment.candidate_spans(list(print_alignment.lines(gray, layout["gutter"])))
    baseline = {tuple(box[:4]): box[4] for box in boxes}
    em = layout["em"]
    font = engine.fonts[layout["face"]]
    evidence = []
    for start, records in by_word.items():
        initial = records[0]
        rect = tuple(initial["box"])
        if rect not in baseline:
            raise ValueError("Lost the earlier registration")
        left, top, right, bottom = rect
        ink = 1.-pixels[top:bottom, left:right].astype(np.float32).reshape(bottom-top, -1)/255
        original = initial["token"]

        def render(word):
            layer = engine.render(font, word)
            return prior.views(layer, em, baseline[rect]-top, initial["size"], ink.shape)

        source = render(original)
        for note in records:
            if any(note[k] != initial[k] for k in ("token", "size", "box")):
                raise ValueError("Word proposals are in different coordinates")
            pos = note["index"]-start
            if not 0 <= pos < len(original) or original[pos] != note["old"]:
                raise ValueError("Invalid source for word replacement")
            word = original[:pos]+note["new"]+original[pos+1:]
            tests = verify_change(ink, source, render(word), note["fit"], controls)
            evidence.append(dict(index=note["index"], new=note["new"], tests=tests))
    return evidence


def select(observations, measures, source, before, edits, method=MAIN):
    """The primary rule can withdraw an edit but cannot promote a defeated alternative."""
    if method not in METHODS or len(before) != len(source):
        raise ValueError("Invalid word review")
    if method == REFERENCE:
        return list(edits)
    checks = {fields(e): e["tests"] for e in measures}
    if len(checks) != len(measures) or any(fields(e) not in checks for e in edits):
        raise ValueError("Missing or duplicate word evidence")
    if method in GUARDS:
        name = {"pose": "pose", "raw": "none", "common": "common"}.get(method, "main")
        policy = {"no_spread": "none", "pixels": "pixels"}.get(method, "all")
        return [e for e in edits if strong(checks[fields(e)][name], policy)]
    which = "no_projection" if method == "reopen" else "positive"
    notes = [n for n in observations["registered"] if fields(n) in checks
             and strong(checks[fields(n)]["main"], "all")]
    return prior.select(notes, source, source if method == DIRECT else before, which)
