"""Separate earlier spelling and token-boundary information by factorial cache exchange."""

from collections import defaultdict
from itertools import permutations
from math import fsum, isclose, isfinite
from statistics import fmean

from .paired_blocks import holm
from .spelling_history import paired
from .token_reuse import CASES


PARTS = "KVR"
STATES = ("AO", "AX", "BO", "BX")
SITES = ("slot", "next")
MEASURES = ("logit", "choice", "mass")
PRIMARY = ("logit_KV", "logit_forward_minus_reverse", "logit_over_next",
           "logit_over_remaining", "logit_only_key", "choice_KV")


def sources(query, matched, altered):
    """Select a history index for K, V and the rest. Low bit in each index denotes X."""
    if query not in (0, 1) or not 0 <= matched < 8 or not 0 <= altered < 8:
        raise ValueError("Expected two switches on each of three parts")
    return tuple(2*(query ^ (1 - ((matched >> j) & 1))) + ((altered >> j) & 1) for j in range(3))


def differences():
    """All insertion orders for replacing none through all three components."""
    for order in permutations(range(3)):
        mask = 0
        steps = {}
        for part in order:
            after = mask | (1 << part)
            steps[PARTS[part]] = mask, after
            mask = after
        yield steps


ORDERS = tuple(differences())


def split(table):
    """Average the mixed finite difference over independent orders of the two interventions."""
    if len(table) != 8 or any(len(r) != 8 or not all(map(isfinite, r)) for r in table):
        raise ValueError("Expected 64 finite observations")
    cells = defaultdict(list)
    for first in ORDERS:
        for second in ORDERS:
            for i, (a, b) in first.items():
                for j, (c, d) in second.items():
                    cells[i+j].append(table[b][d]-table[a][d]-table[b][c]+table[a][c])
    result = {k: fmean(v) for k, v in cells.items()}
    same = table[7][7]-table[7][0]
    different = table[0][7]-table[0][0]
    total = same-different
    if not isclose(fsum(result.values()), total, abs_tol=1e-8):
        raise ValueError("Interaction sum mismatch")
    return dict(result, same=same, different=different, total=total,
                only_key=same-(table[6][7]-table[6][0]), only_value=same-(table[5][7]-table[5][0]),
                forward_minus_reverse=result["KV"]-result["VK"], over_remaining=2*result["KV"]-total)


def summarize_image(observation):
    if set(observation["tables"]) != set(SITES):
        raise ValueError("Expected the decision slot and a control")
    output = {}
    for site, tables in observation["tables"].items():
        if len(tables) != 2:
            raise ValueError("Expected two second-mention queries")
        for name in MEASURES:
            result = [split(t[name]) for t in tables]
            key = name+("_" if site == "slot" else "_next_")
            for k in result[0]:
                v = fmean(r[k] for r in result)
                output[key+k] = 0. if abs(v) < 1.e-12 else v
    for name in MEASURES:
        output[name+"_over_next"] = output[name+"_KV"]-output[name+"_next_KV"]
        for k in ("same", "different", "total"):
            if not isclose(output[name+"_"+k], output[name+"_next_"+k], abs_tol=1e-8):
                raise ValueError("Moving the tested slot altered the intact comparisons")
    return output


def summary(samples, cohort, model, seed):
    """Treat font and image variations of one textual example as repeated measurements."""
    groups = defaultdict(list)
    records = []
    counts, views = {"blocks": (30, 1), "type": (24, 2)}[cohort]
    if len(samples) != counts*views:
        raise ValueError("Missing samples")
    for j, (group, spec, images) in enumerate(samples):
        if spec["status"] != "ok":
            if images:
                raise ValueError("Unexpected scored exclusion")
            continue
        if set(images) != set(CASES) or len({tuple(v["grid"]) for v in images.values()}) != 1:
            raise ValueError("Incomplete image design")
        pieces = [summarize_image(v) for v in images.values()]
        aggregate = {k: fmean(p[k] for p in pieces) for k in pieces[0]}
        groups[group].append(aggregate)
        records.append(dict(model=model, cohort=cohort, group=group, item=j, **aggregate))
    if not groups or any(len(v) != views for v in groups.values()):
        raise ValueError("Missing group member")
    effects = []
    for key in sorted(aggregate):
        vector = [fmean(row[key] for row in groups[g]) for g in sorted(groups)]
        vector = [0. if abs(z) < 1.e-12 else z for z in vector]
        effects.append(dict(model=model, cohort=cohort, term=key, primary=key in PRIMARY, **paired(vector, seed)))
    return effects, records


def adjust(rows, models):
    primary = [r for r in rows if r["primary"]]
    expected = {(m, g, k) for m in models for g in ("blocks", "type") for k in PRIMARY}
    if len(primary) != len(expected) or {(r["model"], r["cohort"], r["term"]) for r in primary} != expected:
        raise ValueError("Incomplete family of interaction tests")
    for r, value in zip(primary, holm([r["sign_p"] for r in primary]), strict=True):
        r["p_holm"] = value
    return rows
