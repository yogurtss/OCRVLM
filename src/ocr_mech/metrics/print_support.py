"""Check all proposed letters against a common typeface and other words on the page."""

from __future__ import annotations

import numpy as np

from . import glyph_neighbors, letter_templates as letters, print_alignment, registered_edit, word_residual


MAIN = "support"
METHODS = (MAIN, "strict", "template", "peer", "word", "majority", "unanimous",
           "without_peer", "weak", "inverted")


def compare(t, method=MAIN):
    """Control the evidence required when a page does not supply a corroborating letter."""
    if method not in METHODS:
        raise ValueError("Unknown evidence rule")
    if not t["measured"]:
        return method != "strict"
    template = t["alternative"] > t["original"]
    peer = t["peer"] > t["own"]
    if method == "inverted":
        peer = t["own"] > t["peer"]
    word = word_residual.strong(t["residual"], "all")
    if method in ("template", "peer", "word"):
        return {"template": template, "peer": peer, "word": word}[method]
    if method == "unanimous":
        return template and peer and word
    if method == "majority":
        return sum((template, peer, word)) >= 2
    if method == "without_peer":
        return template and word
    if method == "weak":
        return template or word or peer
    if peer:
        return template or word
    return template and word and t["residual"]["beta"] > 2/3


def edits(source, after):
    """Track the index of each letter, independent of the mechanism that produced it."""
    if len(source) != len(after):
        raise ValueError("Expected substitution-only word checks")
    out = []
    for i, (a, b) in enumerate(zip(source, after, strict=True)):
        if a != b:
            if a not in letters.ABC or b not in letters.ABC:
                raise ValueError("Expected lowercase letter substitutions")
            out.append(dict(index=i, old=a, new=b))
    return out


def evidence(image, source, after, engine):
    """The page and initial transcript alone determine the registration."""
    sites = {t["index"]: dict(t, measured=False) for t in edits(source, after)}
    if not sites:
        return []
    rgb = np.asarray(image.convert("RGB"))
    plan = engine.align.estimate(rgb, source)
    if plan is None:
        return list(sites.values())
    layout, initial, matched = plan
    face, em = layout["face"], layout["em"]
    bank, font = engine.align.banks[face], engine.fonts[face]
    for path, pairs in (("registered", matched), ("initial", initial)):
        points = print_alignment.letters_at(pairs, em, bank.advances)
        todo = [(i, p) for i, p in enumerate(points) if p.index in sites and "face" not in sites[p.index]]
        if not todo or not 10 <= len(points) <= print_alignment.MAX_SITES:
            continue
        known = [letters.ABC.index(p.symbol) for p in points]
        scores, _, size = letters.align(letters.sample(rgb, points, em), bank.templates, known)
        similarities = glyph_neighbors.similarities(rgb, points, em)
        labels = np.array([p.symbol for p in points])
        words = np.array([p.word for p in points])
        starts = {box[:4]: token.start() for token, box in pairs}
        for i, p in todo:
            item = sites[p.index]
            left, top, right, bottom = p.rect
            if right-left < 3:
                continue
            start = starts[p.rect]
            if p.token != source[start:start+len(p.token)] or p.symbol != item["old"]:
                raise ValueError("Mismatched registration")
            # Condition on all other proposed changes equally, regardless of their eventual decisions.
            new = after[start:start+len(p.token)]
            j = p.index-start
            old = new[:j]+p.symbol+new[j+1:]
            crop = rgb[top:bottom, left:right]
            ink = 1.-crop.astype(np.float32).reshape(bottom-top, -1)/255

            def render(word):
                return registered_edit.views(engine.render(font, word), em, p.baseline-top, size, ink.shape)

            previous, proposed = render(old), render(new)
            target = word_residual.word_fit.unit(ink.ravel())
            fit = registered_edit.contrast(target, previous, proposed)
            usable = max(fit["prior"], fit["best"]) >= .88
            item.update(face=face, route=path, box=list(p.rect), measured=usable,
                        prior=fit["prior"], best=fit["best"])
            if not usable:
                continue
            check = word_residual.verify_change(ink, previous, proposed, fit, False)["main"]
            external = words != p.word

            def support(symbol):
                return float(similarities[i, external & (labels == symbol)].max(initial=0.))

            item.update(original=float(scores[i, size, known[i]]),
                        alternative=float(scores[i, size, letters.ABC.index(item["new"])]),
                        own=support(p.symbol), peer=support(item["new"]), residual=check)
    return list(sites.values())


def select(source, after, notes, method=MAIN):
    if method not in METHODS:
        raise ValueError("Unknown decision method")
    claims = [{k: t[k] for k in ("index", "old", "new")} for t in notes]
    if claims != edits(source, after):
        raise ValueError("Missing, repeated or stale edit evidence")
    return [e for e in notes if compare(e, method)]
