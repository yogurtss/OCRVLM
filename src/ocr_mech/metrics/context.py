"""Score a specified relation, separately from complete transcription."""

import re


def matrix_rows(text):
    match = re.search(r"\\begin\{(?:[bp]?matrix|array)\}(?:\{[crl]+\})?(.+?)\\end\{", text, re.S)
    if not match:
        return []
    return [re.sub(r"[\s{}~]", "", row).split("&") for row in match[1].split(r"\\") if row.strip()]


def formula_tokens(text):
    """Normalize the two unambiguous syntax variants used for our simple terms."""
    text = re.sub(r"\\(?:begin|end)\{(?:aligned|array)\}(?:\{[rlc]+\})?", "", text)
    text = re.sub(r"\\(?:displaystyle|textstyle|left|right|mathrm|,|!|;| )|[\s~&]", "", text)
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = re.sub(r"\{([a-z](?:\+[a-z])?)\\over([a-z])\}", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    text = re.sub(r"\\frac\{([a-z](?:\+[a-z])?)\}\{([a-z])\}", r"F(\1/\2)", text)
    text = re.sub(r"\\sqrt\{([a-z](?:\+[a-z])?)\}", r"R(\1)", text)
    text = re.sub(r"\^\{(\d)\}_\{(\d)\}", r"_{\2}^{\1}", text)
    return re.sub(r"[{}]", "", text)


def event(row, pred):
    """Return the observed bit, or None on missing/ambiguous alignment."""
    kind = row["kind"]
    if kind == "matrix":
        parts = matrix_rows(pred)
        if len(parts) != row["repeat"] + 3 or len(parts[-1]) != 4:
            return None
        blanks = [j for j, val in enumerate(parts[-1]) if val == ""]
        return {(1,): 0, (2,): 1}.get(tuple(blanks))
    if row["task"] == "table":
        lines = [s for s in pred.split("<nl>") if s.strip()]
        if len(lines) != row["gt"].count("<nl>"):
            return None
        tags = re.findall(r"<[fexul]cel>", lines[-1])
        if len(tags) != 4:
            return None
        col = row["family"] % 2 + int(kind == "colspan")
        return {"<ecel>": 0, ("<ucel>" if kind == "rowspan" else "<lcel>"): 1}.get(tags[col])
    if kind == "ocr":
        from ..data.context_pairs import WORDS

        words = re.split("[，,]", re.sub(r"\s+", "", pred))
        if len(words) != row["repeat"] + 1:
            return None
        for i, w in enumerate(WORDS[row["family"]]):
            if words[-1] == w:
                return i
        return None
    text = formula_tokens(pred)
    repeat = row["repeat"]
    if kind == "script":
        marks = re.findall(r"[_^]", text)
        return int(marks[-1] == "^") if len(marks) == repeat + 1 else None
    if kind == "nested":
        terms = text.split("+")
        if len(terms) != repeat + 1:
            return None
        last = terms[-1]
        digit = str(repeat + 1)
        if last.endswith("_i_" + digit):
            return 1
        if last.endswith("_i" + digit):
            return 0
        return None
    if kind == "powers":
        pairs = re.findall(r"_(\d)\^(\d)", text)
        if len(pairs) == repeat + 1:
            digit = str(repeat + 3)
            return {("2", digit): 0, (digit, "2"): 1}.get(pairs[-1])
        return None
    pattern = (
        r"R\(([a-z](?:\+[a-z])?)\)" if kind == "radical" else r"F\(([a-z](?:\+[a-z])?)/[a-z]\)"
    )
    scopes = re.findall(pattern, text)
    return int("+" in scopes[-1]) if len(scopes) == repeat + 1 else None
