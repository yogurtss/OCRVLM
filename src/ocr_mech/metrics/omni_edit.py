"""Page-average normalized Edit over matched OmniDocBench regions.

The matrix supplies GT crops, not page markdown. Keep this score separate from
the official end-to-end matcher and the older project CER/Exact columns.
See https://github.com/opendatalab/OmniDocBench/tree/main/src/metrics
"""

from collections import defaultdict
from functools import lru_cache
import re
from statistics import fmean
import unicodedata

from .behavior import distance


def _uncircle(text):
    text = re.sub(r"\\textcircled\s*\{([^{}]+)\}", r"\1", text)
    return "".join(
        unicodedata.normalize("NFKC", c) if "①" <= c <= "⑳" or "Ⓐ" <= c <= "ⓩ" else c for c in text
    )


@lru_cache(maxsize=1)
def _converter():
    from pylatexenc.latex2text import LatexNodes2Text

    return LatexNodes2Text()


def _inline(match):
    expr = match[1] or match[2] or ""
    expr = re.sub(r"\\[\\_&%^]", "", expr)
    if (
        len(expr) > 128
        or expr.count("{") != expr.count("}")
        or not re.search(r"[\\^_]", expr)
        or re.search(r"\\(?:begin|end|array|matrix|tabular|cases|align|\\)|&", expr)
    ):
        return match[0]
    converter = _converter()
    try:
        return converter.latex_to_text(expr)
    except (ValueError, IndexError, TypeError, RecursionError):
        return expr


def text_key(text):
    """Normalize simple inline TeX and ignore punctuation/spacing in the text stream."""
    s = re.sub(r"\$([^$]*?)\$|\\\((.*?)\\\)", _inline, _uncircle(text))
    s = re.sub(r"[\\/][nt]", "", s)
    return re.sub(r"\W", "", s) or text


# Presentation commands only. Never render or execute a model-generated TeX document.
_STYLE = re.compile(
    r"\\(?:math(?:bfcal|normal|bf|it|bb|cal|scr|frak|sf|tt|rm)|textbf|text|boldmath|"
    r"boldsymbol|operatorname|bm|symbfit|symbf|scriptscriptstyle|notag|nonumber|setlength|coloneqq|"
    r"(?:thick|thin|negmed|med|nobreak)?space|qquad|quad|enspace|substackw|left|right|"
    r"displaystyle|[,;:!])|\$\$"
)


def _remove_annotations(text):
    """Skip balanced tag and phantom arguments, including nested formatting."""
    result = []
    start = 0
    for match in re.finditer(r"\\(?:tag\*?|phantom)\s*\{", text):
        if match.start() < start:
            continue
        depth = 1
        for i in range(match.end(), len(text)):
            if text[i - 1] != "\\":
                depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                result.append(text[start : match.start()])
                start = i + 1
                break
        else:
            break
    return "".join(result) + text[start:]


def formula_key(text):
    """Lightweight Edit input for individual LaTeX regions, independent of CDM."""
    s = _uncircle(text).strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if s.startswith(left) and s.endswith(right):
            s = s[len(left) : -len(right)].strip()
    s = _remove_annotations(s)
    delimited = re.search(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", s)
    if delimited:
        s = delimited[1] or delimited[2]
    s = re.sub(r"\\(?:hspace|begin|end)\{[^{}]*\}|\\arraycolsep[^}]*\}", "", s)
    s = re.sub(r"\\(?:mid|vert)", "|", s)
    s = re.sub(r"\\[{}]|(?<!\\)&|~|\{[lcr| ]+\}", "", s)
    s = _STYLE.sub("", s.strip(".")).replace(" ", "")
    while True:
        prev = s
        s = re.sub(r"\{([A-Za-z0-9.+-]*)\}", r"\1", s)
        s = re.sub(r"([{}])\1+", r"\1", s)
        s = re.sub(
            r"\{([^{}]{1,160})\}",
            lambda m: m[1] if re.search(r"[=+\-^_()\[\]]|\\\\", m[1]) else m[0],
            s,
        )
        if s == prev:
            break
    return re.sub(r"\s+", "", s).lower() or text


@lru_cache(maxsize=8192)
def edit_counts(task, gt, pred):
    normalize = text_key if task == "text" else formula_key
    a, b = normalize(gt), normalize(pred)
    return (0 if a == b else distance(a, b)), max(len(a), len(b))


def page_id(row):
    meta = row.get("meta") or {}
    # group_id can cover several pages of the same document.
    for key in ("parent_page", "source_image", "page_index"):
        if meta.get(key) is not None:
            return (key, meta[key])
    return ("sample", row["sample_id"])


def page_edit(samples, key):
    pages = defaultdict(lambda: [0, 0])
    for sample in samples:
        if key in sample:
            edits, size = sample[key]
            counts = pages[sample["page"]]
            counts[0] += edits
            counts[1] += size
    values = [edits / size for edits, size in pages.values() if size]
    return {key: fmean(values) if values else None, key + "_pages": len(values)}
