"""Score position following and one-word effects without fitting a new gate."""

from collections import Counter, defaultdict

from ..interventions import ink_candidates, visual_decode
from .behavior import distance
from .classical_trial import errors
from .printed_pairs import LETTERS, target


def font_effects(source, truth, proposed, outcome):
    """Count l to t confusion at proposal and acceptance, separately from page errors."""
    before, after = errors(truth, source), errors(truth, outcome["pred"])
    stats = Counter(
        pages=1,
        before=before,
        errors=after,
        better=int(after < before),
        worse=int(after > before),
        spoiled=int(before == 0 < after),
        proposed=len(proposed),
        accepted=len(outcome["edits"]),
        helpful=0,
        harmful=0,
        lt=0,
        lt_harmful=0,
        lt_accepted=0,
    )
    selected = {e["start"] for e in outcome["edits"]}
    for edit in proposed:
        single = errors(truth, ink_candidates.apply(source, [edit]))
        stats["helpful"] += single < before
        stats["harmful"] += single > before
        a, b = edit["old"], edit["new"]
        if len(a) == len(b) and [(x, y) for x, y in zip(a, b) if x != y] == [("l", "t")]:
            stats["lt"] += 1
            stats["lt_harmful"] += single > before
            stats["lt_accepted"] += edit["start"] in selected
    return stats


def omissions(row, texts, observation):
    """Describe where the correct spelling disappeared. Used only after decoding."""
    source = texts["native"]
    words = {w["start"]: w for w in observation["words"]}
    letters = list(LETTERS.finditer(source))
    for form, anchors, truth in zip(row["mode"], row["anchors"], row["targets"], strict=True):
        if form != "X" or target(source, tuple(anchors)) == truth:
            continue
        locations = [
            b for a, b, c in zip(letters, letters[1:], letters[2:]) if [a[0], c[0]] == list(anchors)
        ]
        if len(locations) != 1 or distance(locations[0][0], truth) != 1:
            yield "not_one_edit"
            continue
        word = words.get(locations[0].start())
        if not word:
            yield "unmatched"
        elif not any(o["new"].rstrip(".,;:!?") == truth for o in word["options"]):
            yield "absent"
        else:
            best = ink_candidates.best(word, "pool")
            if not best or best["new"].rstrip(".,;:!?") != truth:
                yield "filtered"
            elif target(texts["guided"], tuple(anchors)) != truth:
                yield "declined"
            else:
                yield "fixed"


def location_pairs(rows, predictions, model):
    groups = defaultdict(dict)
    methods = None
    for row in rows:
        texts = predictions[row["sample_id"]]
        if methods is None:
            methods = tuple(texts)
        pages = groups[row["group_id"], row["face"], row["color"]]
        if set(texts) != set(methods) or row["mode"] in pages:
            raise ValueError("Missing reader or duplicate page")
        pages[row["mode"]] = (row, texts)
    totals = defaultdict(Counter)
    for pages in groups.values():
        if set(pages) != {"OO", "OX", "XO", "XX"}:
            raise ValueError("Need four position variants")
        for method in methods:
            good = {}
            what = {}
            for mode, (row, texts) in pages.items():
                actual = [target(texts[method], tuple(hint)) for hint in row["anchors"]]
                good[mode] = actual == row["targets"]
                what[mode] = actual
            totals[method].update(
                groups=1,
                crossed=int(good["OX"] and good["XO"]),
                all_four=int(all(good.values())),
                identical=int(what["OX"] == what["XO"]),
                unlocated=int(None in what["OX"] or None in what["XO"]),
            )
    for method, metrics in totals.items():
        yield dict(model=model, method=method, **metrics)


def account(tally, source, truth, edit, scores, recovered):
    """An edit counts as helpful only if applying it *alone* reduces full text errors."""
    if "skipped" in scores:
        raise ValueError("Skipped candidate in the English transfer trial")
    before = errors(truth, source)
    change = before - errors(truth, ink_candidates.apply(source, [edit]))
    a, b = scores["lengths"]
    subgroups = (
        "all",
        "gap" if recovered else "matched",
        edit["action"],
        "equal" if a == b else ("longer" if b > a else "shorter"),
    )
    for mode in ("pool", "lm", "bonus", "no_mask", "distant", "guided"):
        accept = mode == "pool" or visual_decode.accepts(edit, scores, mode)
        for group in subgroups:
            tally[group, mode].update(
                attempts=1,
                accepted=int(accept),
                helpful=int(accept and change > 0),
                harmful=int(accept and change < 0),
                neutral=int(accept and change == 0),
                missed=int(not accept and change > 0),
                net=change if accept else 0,
            )
