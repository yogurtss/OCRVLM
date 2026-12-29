"""Factor exact token reuse at separate mentions of the same printed word."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import isclose
from statistics import fmean

from .history_recode import CASES, decode, single
from .paired_blocks import holm
from .spelling_history import paired


FACTORS = ("target", "cue")
CUTS = ("A", "B")
FORMS = ("O", "X")


def encode(tok, text):
    ids = tok.encode(text, add_special_tokens=False) if text else []
    if decode(tok, ids) != text or set(ids).intersection(tok.all_special_ids):
        raise ValueError("Lossy or special token in prefix")
    return ids


def recodings(tok, words, factor):
    """Move just one boundary. Preserve #IDs and the ordinal of the distinguishing token."""
    if factor not in FACTORS or set(words) != set(FORMS):
        raise ValueError("Unrecognized comparison")
    a, b = [" "+words[k] for k in FORMS]
    pos, = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    n = len(a)

    @lru_cache(maxsize=None)
    def atom(text):
        return single(tok, text)

    @lru_cache(maxsize=None)
    def parts(text):
        return encode(tok, text)

    def choices():
        for start in range(pos+1):
            if factor == "target":
                # Slide the right edge of the decision ID. The query is unchanged.
                for end in range(pos+2, n+1):
                    stops = []
                    for r in range(pos+1, end):
                        if all(atom(v) is not None for v in (a[start:r], b[start:r], a[r:end])):
                            stops.append(r)
                    for i, u in enumerate(stops):
                        for v in stops[i+1:]:
                            yield start, end, u, v, start
            else:
                # Slide the left edge of the preceding ID. Both choices stay identical.
                for end in range(pos+1, n+1):
                    if any(atom(w[start:end]) is None for w in (a, b)):
                        continue
                    for begin in range(start-2):
                        stops = [r for r in range(begin+1, start) if atom(a[begin:r]) is not None
                                 and atom(a[r:start]) is not None]
                        for i, u in enumerate(stops):
                            for v in stops[i+1:]:
                                yield begin, end, u, v, start

    candidates = []
    for begin, end, x, y, start in choices():
        lead, tail = parts(a[:begin]), parts(a[end:])
        idx = len(lead)+(0 if factor == "target" else 2)
        forms = {}
        for mode, z in zip(CUTS, (x, y), strict=True):
            paths = {}
            for key, text in zip(FORMS, (a, b), strict=True):
                pieces = [text[begin:z], text[z:end]] if factor == "target" else [
                    text[begin:z], text[z:start], text[start:end]]
                encoded = lead + [atom(p) for p in pieces] + tail
                if decode(tok, encoded) != text:
                    raise ValueError("Moved boundary altered the surface string")
                paths[key] = encoded
            forms[mode] = paths
        size = len(forms["A"]["O"])
        # Minimize fragmentation, then deviations from both native tokenizations equally.
        edits = sum(len(set(path)^set(parts(w))) for mode in CUTS
                    for w, path in zip((a, b), forms[mode].values(), strict=True))
        criteria = (size, edits, begin, end, x, y, start)
        candidates.append((criteria, dict(index=idx, forms=forms, move=[x, y], target_start=start)))
    if not candidates:
        return None
    return min(candidates, key=lambda pair: pair[0])[1]


def verify(tok, words, factor, modes):
    i = modes["index"]
    a, b = [modes["forms"][k] for k in CUTS]
    if len({len(path) for m in (a, b) for path in m.values()}) != 1:
        raise ValueError("Encoding lengths differ")
    for m in (a, b):
        for key in FORMS:
            if decode(tok, m[key]) != " "+words[key]:
                raise ValueError("Visible text changed")
        if [j for j, (x, y) in enumerate(zip(m["X"], m["O"])) if x != y] != [i]:
            raise ValueError("Changed multiple tokens or wrong slot")
    slots = [i, i+1] if factor == "target" else [i-2, i-1]
    for key in FORMS:
        if [j for j, (x, y) in enumerate(zip(a[key], b[key])) if x != y] != slots:
            raise ValueError("Re-encoding changed other positions")
    ids = {m[k][i] for m in (a, b) for k in FORMS}
    if len(ids) != (4 if factor == "target" else 2):
        raise ValueError("Reused vocabulary entries")


def design(tok, frame, words, factor):
    """The bridge and its token IDs are shared. Stop before the first distinguishing ID."""
    if not frame["before"].endswith(" ") or not frame["bridge"].endswith(" "):
        return dict(status="boundary")
    data = recodings(tok, words, factor)
    if data is None:
        return dict(status="unsplittable")
    verify(tok, words, factor, data)
    start = encode(tok, frame["before"][:-1])
    middle = encode(tok, frame["bridge"][:-1])
    i = data["index"]
    modes = data["forms"]
    if not middle:
        return dict(status="short")
    histories, endings, queries = {}, {}, {}
    for cut in CUTS:
        paths = modes[cut]
        queries[cut] = paths["O"][:i]
        endings[cut] = {k: paths[k][i:] for k in FORMS}
        for key in FORMS:
            ids = start+paths[key]+middle
            if len(ids)+i >= 512:
                return dict(status="long")
            histories[cut+key] = ids
            for readout in CUTS:
                for name in FORMS:
                    full = ids+modes[readout][name]
                    expected = frame["before"]+words[key]+frame["bridge"]+words[name]
                    if decode(tok, full) != expected:
                        raise ValueError("Unexpected prefix")
    return dict(status="ok", slot=len(start)+i, move=data["move"], histories=histories,
                queries=queries, endings=endings, codes=modes)


PRIMARY = ("history_interaction", "pair_interaction", "value_minus_key_interaction", "greedy_interaction")
INTERVENTIONS = ("key", "value", "pair", "next")
COMBINATIONS = ("AA", "AB", "BA", "BB")


def score_cell(readouts):
    """Different histories on one image, measured from exactly the same decision query."""
    expected = {h+suffix for h in FORMS for suffix in ("", *INTERVENTIONS)}
    if set(readouts) != expected:
        raise ValueError("Missing history endpoint")

    def strength(key, mode):
        r = readouts[key]
        if mode == "greedy":
            return (int(r["winner"] == "X")-int(r["winner"] == "O"))/2
        return r["logits"]["X"]-r["logits"]["O"]

    def change(field, operation=""):
        x = strength("X", field)
        o = strength("O", field)
        if not operation:
            return x-o
        # Positive means that installing X moved toward X or installing O moved toward O.
        return ((strength("O"+operation, field)-o)+(x-strength("X"+operation, field)))/2

    result = {k: change("logits", k) for k in INTERVENTIONS}
    result.update(history=change("logits"), greedy=change("greedy"), greedy_pair=change("greedy", "pair"))
    result["value_minus_key"] = result["value"]-result["key"]
    result["excess_over_next"] = result["pair"]-result["next"]
    result["key_share"] = (result["pair"]-result["value_minus_key"])/2
    result["value_share"] = (result["pair"]+result["value_minus_key"])/2
    result["unexplained"] = result["history"]-result["pair"]
    result["off_pair"] = sum(readouts[h]["winner"] == "?" for h in FORMS)/2
    result["choice_mass"] = fmean(readouts[h]["mass"] for h in FORMS)
    result["preference"] = fmean(strength(h, "logits") for h in FORMS)
    return result


def cell_table(images):
    if set(images) != set(CASES) or len({tuple(row["grid"]) for row in images.values()}) != 1:
        raise ValueError("Incomplete or misaligned image conditions")
    if any(set(img["responses"]) != set(COMBINATIONS) for img in images.values()):
        raise ValueError("Expected two-by-two assignment")
    result = {}
    for key in COMBINATIONS:
        values = {c: score_cell(r["responses"][key]) for c, r in images.items()}
        means = {k: fmean(z[k] for z in values.values()) for k in values["OO"]}
        face = {k: v["preference"] for k, v in values.items()}
        means["local_ink"] = fmean(face[c+"X"]-face[c+"O"] for c in FORMS)
        means["earlier_ink"] = fmean(face["X"+c]-face["O"+c] for c in FORMS)
        for printed in FORMS:
            for name in ("history", "pair", "greedy"):
                means[name+"_on_"+printed] = fmean(values[c+printed][name] for c in FORMS)
        result[key] = means
    return result


def contrasts(cells):
    if set(cells) != set(COMBINATIONS):
        raise ValueError("Missing combination")
    out = {}
    for metric in cells["AA"]:
        same = fmean(cells[c][metric] for c in ("AA", "BB"))
        different = fmean(cells[c][metric] for c in ("AB", "BA"))
        out[metric+"_same"] = same
        out[metric+"_different"] = different
        out[metric+"_interaction"] = same-different
    for k in ("same", "different", "interaction"):
        if not isclose(out["key_share_"+k]+out["value_share_"+k], out["pair_"+k], abs_tol=1e-7):
            raise ValueError("Key and value decomposition did not close")
    return out


def summary(samples, cohort, factor, model, seed):
    """Pool both fonts of a word before inference. Never drop images as a function of logits."""
    units, views = {"blocks": (30, 1), "type": (24, 2)}[cohort]
    groups = defaultdict(list)
    output = []
    for index, (group, spec, images) in enumerate(samples):
        if spec["status"] != "ok":
            if images:
                raise ValueError("Unexpected readings for unsupported encoding")
            continue
        cells = cell_table(images)
        for cut, fields in cells.items():
            output.append(dict(model=model, cohort=cohort, factor=factor, group=group,
                               item=index, encoding=cut, **fields))
        groups[group].append(contrasts(cells))
    if len(samples) != units*views or not groups or any(len(g) != views for g in groups.values()):
        raise ValueError("Incomplete group")
    data = [groups[k] for k in sorted(groups)]
    effects = []
    for term in sorted(data[0][0]):
        vector = [fmean(x[term] for x in g) for g in data]
        effects.append(dict(model=model, cohort=cohort, factor=factor, term=term,
                            primary=term in PRIMARY, **paired(vector, seed)))
    return effects, output


def adjusted(rows, models):
    expected = {(m, c, f, k) for m in models for c in ("blocks", "type") for f in FACTORS for k in PRIMARY}
    family = [r for r in rows if r["primary"]]
    if len(family) != len(expected) or expected != {
            (r["model"], r["cohort"], r["factor"], r["term"]) for r in family}:
        raise ValueError("Incomplete or duplicated tests")
    for r, value in zip(family, holm([r["sign_p"] for r in family]), strict=True):
        r["p_holm"] = value
    return rows
