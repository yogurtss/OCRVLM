"""Canonicalized LaTeX formula metrics (semantic/structural edit distance & exact match).

Separates true symbol/structural recognition errors (e.g., ``t^4 -> t^2``, ``P_x -> P_t``,
``10^6 -> 10^{-6}``, nested subscript collapse, dropped symbols, corrupted LaTeX commands)
from cosmetic LaTeX formatting differences (``$$`` vs ``\\[...\\]``, ``\\vec`` vs
``\\overrightarrow``, ``\\left``/``\\right`` sizing, spacing commands, single-token braces).
"""

from __future__ import annotations

import re


def canonicalize_latex(text: str) -> str:
    """Normalize cosmetic LaTeX formatting while preserving all mathematical symbols & structure."""
    s = text.strip()
    # Strip outer display math delimiters
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$") and not s.endswith(r"\$"):
        s = s[1:-1].strip()
    # Strip layout-only environment wrappers (keep matrix/cases/frac/sqrt structure!)
    s = re.sub(r"\\begin\{(?:array|aligned|align\*?|equation\*?|gather\*?)\}(?:\{[^}]*\})?", "", s)
    s = re.sub(r"\\end\{(?:array|aligned|align\*?|equation\*?|gather\*?)\}", "", s)
    # Strip purely visual sizing & spacing macros
    s = re.sub(
        r"\\(?:displaystyle|textstyle|scriptstyle|left|right|bigl?|bigr?|Bigl?|Bigr?|biggl?|biggr?|Biggl?|Biggr?|quad|qquad|limits|nolimits|,|;|:|!|~)",
        "",
        s,
    )
    # Normalize font/operator wrappers while preserving inner content
    for _ in range(3):
        s = re.sub(r"\\(?:mathrm|mathbf|mathit|boldsymbol|bm|text|mbox|operatorname\*?)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\bf ", "").replace("\\rm ", "")
    # Canonicalize equivalent symbol aliases
    replacements = (
        ("\\overrightarrow", "\\vec"),
        ("\\longrightarrow", "\\to"),
        ("\\rightarrow", "\\to"),
        ("\\ldots", "\\dots"),
        ("\\cdots", "\\dots"),
        ("\\le ", "\\leq "),
        ("\\ge ", "\\geq "),
        ("\\varepsilon", "\\epsilon"),
        ("\\varphi", "\\phi"),
        ("\\cdot", "\\times"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Remove alignment ampersands and whitespace
    s = s.replace("&", "").replace("~", "")
    s = re.sub(r"\s+", "", s)
    # Collapse trivial single-character script braces: ^{2} -> ^2, _{i} -> _i
    s = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", s)
    # Collapse redundant outer double braces {{...}} -> {...}
    for _ in range(3):
        s = re.sub(r"\{\{([^{}]*)\}\}", r"{\1}", s)
    return s


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def formula_canon_cer(gt: str, pred: str) -> float:
    """Normalized edit distance between canonicalized LaTeX strings."""
    cg = canonicalize_latex(gt)
    cp = canonicalize_latex(pred)
    if not cg:
        return 0.0 if not cp else 1.0
    return _levenshtein(cg, cp) / len(cg)


def formula_canon_exact(gt: str, pred: str) -> bool:
    """Exact match after cosmetic LaTeX canonicalization."""
    return canonicalize_latex(gt) == canonicalize_latex(pred)
