"""Flag loss of text extent. No changes to the contents of the competing transcripts."""

from .behavior import distance


MAIN = "retained_checked"
RULES = (MAIN, "edge_only", "length_only", "both_ends_only", "always_revert", "nearer")


def letters(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def suspect(original, proposal):
    """Use only the two complete answers to decide whether a strip check is warranted."""
    a, b = letters(original), letters(proposal)
    if not a or a == b:
        return None
    if not b:
        return "empty"
    if len(a) > 2*len(b):
        return "collapse"
    if a.startswith(b) or a.endswith(b):
        return "edge"
    if len(b) <= 2*len(a) and a in b and not b.startswith(a) and not b.endswith(a):
        return "overhang"
    return None


def needs_lines(original, proposal, rule=MAIN):
    if rule not in RULES:
        raise ValueError("Unknown retention rule")
    if rule == "nearer":
        return letters(original) != letters(proposal)
    kind = suspect(original, proposal)
    return kind in {
        MAIN: ("edge", "collapse", "overhang"),
        "edge_only": ("edge",), "length_only": ("collapse",), "both_ends_only": ("overhang",),
        "always_revert": (),
    }[rule]


def choose(original, proposal, lines, rule=MAIN):
    """Keep either the entire original or the entire proposal, including spacing and punctuation."""
    risk = suspect(original, proposal)
    check = needs_lines(original, proposal, rule)
    fallback = risk == "empty" or (rule == "always_revert" and risk is not None)
    if check:
        a, b = letters(original), letters(proposal)
        c = "".join(letters(s) for s in lines)
        if rule == "nearer":
            fallback = bool(c) and distance(c, a) < distance(c, b)
        elif risk == "edge":
            fallback = c == a
        elif risk == "collapse":
            fallback = len(c) > 2*len(b)
        elif risk == "overhang":
            fallback = c != b
    return dict(pred=original if fallback else proposal, risk=risk, reverted=fallback,
                extra=len(lines) if check else 0)
