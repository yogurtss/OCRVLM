"""Measure the sensitivity of typed OCR scores to equivalent transcription conventions."""

import re
import unicodedata


LETTER = "a-zA-ZΑ-ΡΣ-Ωα-ω"
LOW = "₀₁₂₃₄₅₆₇₈₉"
HIGH = "⁰¹²³⁴⁵⁶⁷⁸⁹"
INLINE = re.compile(r"([" + LETTER + "])([" + LOW + "]+|[" + HIGH + "]+)")
SCRIPT = re.compile(r"([" + LETTER + r"])[_^]\{\s*([" + LETTER + r"0-9]+)\s*\}")
FONT = re.compile(r"\{\s*\\(bf|rm)\s+([a-zA-Z0-9])\s*\}")
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[{}%]")
TEXT = re.compile(r"\\(?:text[a-zA-Z]*|m?box|hbox|vbox|operatorname|label|begin|end)\s*$")


def formula(text):
    """Expand old-style font commands only for one alphanumeric atom in its own group.

    This is a narrow transcription convention for math crops, not a TeX parser. Skip
    text arguments and leave comments, malformed groups and literal environments alone.
    """
    if not FONT.search(text) or re.search(r"\\(?:verb|begin\s*\{verbatim|def|newcommand)", text):
        return text
    allowed = set()
    blocked = []
    for mark in TOKEN.finditer(text):
        if mark[0] == "%":
            return text
        if mark[0] == "{":
            parent = blocked[-1] if blocked else False
            i = mark.start()
            blocked.append(parent or bool(TEXT.search(text[:i])))
            if not blocked[-1]:
                allowed.add(i)
        elif mark[0] == "}":
            if not blocked:
                return text
            blocked.pop()
    if blocked:
        return text

    def expand(match):
        if match.start() not in allowed:
            return match[0]
        command = "mathbf" if match[1] == "bf" else "mathrm"
        return "{\\" + command + "{" + match[2] + "}}"

    return FONT.sub(expand, text)


def inline(text):
    """Write existing Latin/Greek subscript and superscript digits as explicit scripts."""
    def expand(match):
        sign = "_" if match[2][0] in LOW else "^"
        return match[1] + sign + "{" + unicodedata.normalize("NFKC", match[2]) + "}"

    return INLINE.sub(expand, text)


def retain(original, review):
    """Optional decision separate from formatting. Keep scripts if removal is the only edit."""
    before, after = inline(original), inline(review)
    return before if SCRIPT.sub(r"\1\2", before) == after else after


def variants(task, original, review):
    if task not in ("formula", "text"):
        raise ValueError("Expected formula or paragraph")
    convert = formula if task == "formula" else inline
    before, after = map(convert, (original, review))
    out = dict(native=original, review=review, native_format=before, review_format=after)
    if task == "text":
        out["retain"] = retain(original, review)
    return out
