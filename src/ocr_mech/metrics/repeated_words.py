"""Find a repeated word without a label, and reconcile short rereads of its next occurrence."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import re

from .history_recode import decode, parts


WORD = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]{4,24}(?![A-Za-z0-9_])")
ROUTES = ("baseline", "retry", "mask", "remote", "split", "elsewhere", "local_mask", "local_split", "either")
PRIMARY = "local_mask"
MAX_QUERIES = 12


def valid(tok, text, limit=512):
    ids = tok.encode(text, add_special_tokens=False)
    return (0 < len(ids) < limit and "�" not in text and decode(tok, ids) == text
            and not set(ids).intersection(tok.all_special_ids))


def recode_other(tok, ids, start, extra):
    """Split one or more tokens in the bridge. Add exactly the requested number of IDs."""
    if extra <= 0 or start >= len(ids)-1:
        return None
    stop = len(ids)-1

    @lru_cache(maxsize=None)
    def expansions(i):
        text = decode(tok, [ids[i]])
        if not re.fullmatch(r" ?[a-zA-Z]+", text):
            return {}
        choices = {}
        for n in range(1, min(len(text), extra+1)):
            code = parts(tok, text, n+1)
            if code and decode(tok, code) == text:
                choices[n] = code
        return choices

    # Prefer one altered token. Break ties by shorter distance to the middle of the bridge.
    order = sorted(range(start, stop), key=lambda i: (abs(2*i-start-stop+1), i))
    solutions = {0: {}}
    for i in order:
        for old, prefix in list(solutions.items()):
            for step, code in expansions(i).items():
                k = old+step
                if k <= extra and (k not in solutions or len(prefix)+1 < len(solutions[k])):
                    solutions[k] = {**prefix, i: code}
        if len(solutions.get(extra, {})) == 1:
            break
    if extra not in solutions:
        return None
    mapping = solutions[extra]
    return [z for i, t in enumerate(ids) for z in mapping.get(i, [t])]


def proposal(tok, raw, earlier, current, limit):
    """Recover exact ID boundaries inside the original prefix. No supplied candidate or position."""
    left = raw[:current.start()].rstrip()
    seq = tok.encode(left, add_special_tokens=False)
    x, y = earlier.span()
    if raw[x-1:x] == " " and x:
        x -= 1
    start = tok.encode(raw[:x], add_special_tokens=False)
    end = tok.encode(raw[:y], add_special_tokens=False)
    lo, hi = len(start), len(end)
    if (not 0 <= lo < hi < len(seq) < limit or end[:lo] != start or seq[:hi] != end
            or decode(tok, seq) != left or decode(tok, seq[lo:hi]) != raw[x:y]):
        return None
    width = hi-lo
    mid = hi+(len(seq)-1-hi-width)//2
    remote = [mid, mid+width] if mid >= hi else None
    variants = {"retry": seq}
    letters = [v for c in raw[x:y] for v in tok.encode(c, add_special_tokens=False)]
    extra = len(letters)-width
    if extra > 0 and len(seq)+extra < limit:
        variants["split"] = start+letters+seq[hi:]
        other = recode_other(tok, seq, hi, extra)
        if other is not None:
            variants["elsewhere"] = other
    for name, ids in variants.items():
        expected = len(seq)+(extra if name != "retry" else 0)
        if len(ids) != expected or ids[-1] != seq[-1] or decode(tok, ids) != left:
            raise ValueError("Recoding altered text or final query")
    return dict(start=current.start(), word=current.group(), previous=earlier.start(), left=left,
                mask=[lo, hi], remote=remote, variants=variants)


def plan(tok, raw, limit=512):
    if not valid(tok, raw, limit):
        return dict(status="unsupported", repeated=0, aligned=0, queries=[])
    latest, queries = {}, []
    repeated = aligned = 0
    for current in WORD.finditer(raw):
        key = current.group()
        prev = latest.get(key)
        latest[key] = current
        if prev is None or current.start() == 0 or not raw[current.start()-1].isspace():
            continue
        repeated += 1
        spec = proposal(tok, raw, prev, current, limit)
        if spec is not None:
            aligned += 1
            if len(queries) < MAX_QUERIES:
                queries.append(spec)
    return dict(status="ok", repeated=repeated, aligned=aligned, queries=queries)


def one_letter(word, candidate):
    return (isinstance(candidate, str) and bool(WORD.fullmatch(candidate)) and len(candidate) == len(word)
            and sum(x != y for x, y in zip(word, candidate)) == 1
            and all(x.islower() == y.islower() for x, y in zip(word, candidate)))


def choose(word, readings):
    """The masked and re-encoded comparisons have separate negative controls."""
    out = dict.fromkeys(ROUTES, word)
    if one_letter(word, readings["retry"]):
        out["retry"] = readings["retry"]
    if readings["retry"] != word:
        return out
    for key in ("mask", "remote", "split", "elsewhere"):
        if one_letter(word, readings.get(key)):
            out[key] = readings[key]
    for local, control in (("mask", "remote"), ("split", "elsewhere")):
        if readings.get(control) == word:
            out["local_"+local] = out[local]
    supported = {out[k] for k in ("local_mask", "local_split")} - {word}
    if len(supported) == 1:
        out["either"], = supported
    return out


def revise(tok, raw, planned, answers, limit=512):
    if len(answers) != len(planned["queries"]):
        raise ValueError("Missing readings")
    proposals = {k: [] for k in ROUTES}
    info = Counter()
    end = 0
    for spec, reads in zip(planned["queries"], answers, strict=True):
        start, word = spec["start"], spec["word"]
        if start < end or raw[start:start+len(word)] != word or raw[:start].rstrip() != spec["left"]:
            raise ValueError("Site not in the initial reading")
        end = start+len(word)
        expected = set(spec["variants"]) | {"mask"}
        if spec["remote"] is not None:
            expected.add("remote")
        if set(reads) != expected:
            raise ValueError("Missing intervention or control")
        words = {k: v["word"] for k, v in reads.items()}
        options = choose(word, words)
        info.update(queries=1, confirmed=words["retry"] == word, matched_mask="remote" in words,
                    matched_split="elsewhere" in words, generated=sum(len(v["tokens"]) for v in reads.values()))
        for k, new in options.items():
            if new != word:
                proposals[k].append(dict(offset=start, word=word, new=new))
    outcomes = {}
    for k, items in proposals.items():
        value = list(raw)
        for item in items:
            a, b = item["offset"], item["offset"]+len(item["word"])
            value[a:b] = item["new"]
        text = "".join(value)
        refused = bool(items and not valid(tok, text, limit))
        outcomes[k] = dict(pred=raw if refused else text, edits=[] if refused else items, refused=refused)
    return dict(results=outcomes, stats=dict(info))
