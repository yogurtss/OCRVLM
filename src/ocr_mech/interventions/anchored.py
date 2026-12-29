"""Plausible edits to a complete OCR unit, with both ends aligned in token space.

Only the current image, its unmodified greedy output and the public task prompt
are available here. In particular, no ground truth candidate or location enters
proposal generation. Structural alternatives are evaluated even at very
confident positions where top-k alone cannot recover them.
"""

from __future__ import annotations

import re

from .view_replay import safe_output, well_formed_table

# Restrict grammar proposals to a small, unambiguous subset of LaTeX.
# Preserve every visible atom, varying only its placement.
SCRIPT = re.compile(r"([_^])\{([A-Za-z])(?:([_^])\{(\d{1,3})\}|(\d{1,3}))\}")
CELL = re.compile("<[felux]cel>")
EMPTY = re.compile("<[elu]cel>")


def script_alternatives(s):
    matches = list(SCRIPT.finditer(s))
    for m in reversed(matches):
        sign, symbol, nested, inside, flat = m.groups()
        if nested and nested != sign:
            continue
        # A literal numeric index on a different atom in isolation is not a repeat.
        if not any(t.start() < m.start() and t.groups()[:2] == m.groups()[:2] for t in matches):
            continue
        body = inside if nested else sign + "{" + flat + "}"
        yield "script", s[: m.start()] + sign + "{" + symbol + body + "}" + s[m.end() :]


def table_alternatives(s):
    """Preserve every content cell, row boundary and column count."""
    if not well_formed_table(s):
        return
    prior = {}
    offsets = 0
    choices = []
    for row_idx, line in enumerate(s.split("<nl>")[:-1]):
        for col, cell in enumerate(CELL.finditer(line)):
            tag = cell[0]
            if not EMPTY.fullmatch(tag):
                continue
            prev = prior.get(col)
            prior[col] = (row_idx, tag)
            if prev is None:
                continue
            i = offsets + cell.start()
            for new in ("<ecel>", "<ucel>", "<lcel>"):
                if tag == new or "<ecel>" not in (tag, new):
                    continue
                # Same-column copies only. Row/column zero must have an owner.
                other = tag if new == "<ecel>" else new
                if other == "<lcel>" and (not col or prev[1] == "<ucel>"):
                    continue
                if other == "<ucel>" and (prev[1] == "<lcel>" or row_idx <= prev[0] + 1):
                    continue
                value = s[:i] + new + s[i + len(tag) :]
                choices.append((prev[1] == tag, i, value))
        offsets += len(line) + 4
    for _, _, value in sorted(choices, reverse=True):
        if well_formed_table(value):
            yield "repeat", value


def aligned_tail(ids, proposed, eos, horizon):
    """Trim common prefix, then keep a matched right anchor or EOS on both paths."""
    i = 0
    common = min(len(ids), len(proposed))
    while i < common and ids[i] == proposed[i]:
        i += 1
    if len(ids) == len(proposed) == i:
        return None
    suffix = 0
    while suffix < common - i and ids[-suffix - 1] == proposed[-suffix - 1]:
        suffix += 1
    j = len(ids) - suffix
    k = len(proposed) - suffix
    end = min(j + horizon, len(ids) + 1)
    tail = (proposed + [eos])[i : k + horizon]
    return i, j, k, end, tail


def split_paths(context, a, b, start, pa, pb, paths):
    """Split only the native divergent region. Never retokenize its common right anchor."""

    def split(tokens):
        text = context.tok.decode(tokens, skip_special_tokens=True)
        return [t for ch in text for t in context.encode(ch)]

    expanded = [split(a[start:pa]), split(b[start:pb])]
    if not all(expanded):
        return None
    altered = [a[:start] + expanded[0] + paths[0][pa:], b[:start] + expanded[1] + paths[1][pb:]]
    if any(
        context.tok.decode(x, skip_special_tokens=True)
        != context.tok.decode(y, skip_special_tokens=True)
        for x, y in zip(paths, altered, strict=True)
    ):
        return None
    offset = next((i for i, (x, y) in enumerate(zip(*altered, strict=False)) if x != y), None)
    if offset is None:
        return None
    return altered, offset, [len(e) for e in expanded]


def text_edits(base, old, new, prefix):
    """Use decoded character boundaries. A BPE split can also consume future text."""
    if not old or not new or "�" in old + new + prefix or not base.startswith(prefix + old):
        return
    if old[0].isspace() != new[0].isspace():
        return
    lo = len(prefix)
    n = len(new)
    right = base[lo:]
    replace = prefix + new + right[n:]
    if len(right) >= n and new != right[:n] and replace != base:
        yield "glyph", replace
    # Explicitly limited insertion. Do not free-run from a changed prefix.
    if n <= 2 and new[0] not in right[:1] and not new.isspace():
        yield "insert", prefix + new + right
    if len(old) > 1 and new == old[:1]:
        return
    if n == 1 and right[1:2] == new:
        yield "delete", prefix + right[1:]
    if len(old) != n and n <= 4 and len(old) <= 4:
        yield "piece", prefix + new + right[len(old) :]


def allowed(task, base, pred, kind):
    if kind == "script":
        return True
    if task == "formula":
        if not safe_output(task, base, pred):
            return False
        # A local glyph proposal must not create, drop or change a macro or scope.
        fixed = r"\\[A-Za-z]+|\\.|[_^{}&$]"
        return re.findall(fixed, base) == re.findall(fixed, pred)
    if task == "table" and kind != "repeat":
        if re.findall(r"<[^<>]+>", base) != re.findall(r"<[^<>]+>", pred):
            return False
    return safe_output(task, base, pred)


def proposals(adapter, ids, base, task, limit, cfg, ranked):
    tok = adapter.tok
    budget = cfg.max_sites
    seen = {base}
    used = set()
    branches = []

    def add(kind, s):
        if s in seen or not allowed(task, base, s, kind):
            return
        seen.add(s)
        seq = tok.encode(s, add_special_tokens=False)
        if len(seq) >= limit or tok.decode(seq, skip_special_tokens=True) != s:
            return
        if set(seq).intersection(tok.all_special_ids):
            return
        aligned = aligned_tail(ids, seq, tok.eos_token_id, cfg.horizon)
        if aligned is None:
            return
        i, j, k, end, tail = aligned
        if max(j - i, k - i) > 24:
            return
        branches.append((i, 0, end, tail, kind, s, len(seq)))

    if tok.decode(ids, skip_special_tokens=True) != base:
        return []
    grammar = (
        script_alternatives
        if task == "formula"
        else table_alternatives
        if task == "table"
        else None
    )
    if grammar:
        for kind, s in grammar(base):
            add(kind, s)
            if len(branches) >= budget:
                break
    for _, i, _, token in ranked:
        if i in used:
            continue
        used.add(i)
        original = tok.decode([ids[i]], skip_special_tokens=True)
        new = tok.decode([token], skip_special_tokens=True)
        prefix = tok.decode(ids[:i], skip_special_tokens=True)
        if task == "table" and EMPTY.fullmatch(original):
            if EMPTY.fullmatch(new) and base.startswith(prefix + original):
                add("repeat", prefix + new + base[len(prefix) + len(original) :])
        else:
            for kind, pred in text_edits(base, original, new, prefix):
                add(kind, pred)
        if len(used) >= budget or len(branches) >= 3 * budget:
            break
    return branches[: 3 * budget]
