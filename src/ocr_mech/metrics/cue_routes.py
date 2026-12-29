"""Split the contribution of the remaining keys and values by three disjoint time ranges."""

from collections import defaultdict
from math import fsum, isclose, isfinite
from statistics import fmean

from . import token_binding as binding, token_reuse
from .paired_blocks import holm
from .spelling_history import paired


ROUTES = ("near", "far", "later")
PRIMARY = ("logit_cue", "logit_later", "logit_cue_minus_later", "logit_near_minus_far",
           "logit_direct_minus_rest", "choice_cue")
MIXED = tuple(range(4, 28))


def donors(query, match, spelling):
    """Two target rows K/V, preceding ID, preceding pair's first ID, and all other state."""
    if query not in (0, 1) or not 0 <= match < 32 or not 0 <= spelling < 8:
        raise ValueError("Invalid assignment")
    return tuple(2*(query ^ (1-((match >> i) & 1))) + ((spelling >> min(i, 2)) & 1) for i in range(5))


def complete(old, partial):
    """The eight endpoints where both preceding rows use the remaining-state donor are known."""
    if len(old) != 8 or len(partial) != len(MIXED):
        raise ValueError("Missing complete or mixed assignments")
    return old[:4]+partial+old[4:]


def decompose(table):
    """Use nested orders on the first (cut) axis only. The spelling order remains K,V,R."""
    if len(table) != 32 or any(len(v) != 8 or not all(map(isfinite, v)) for v in table):
        raise ValueError("Expected 32 cuts crossed with eight spelling swaps")
    outer = binding.split(table[:4]+table[-4:])
    # At the moment R enters the outer order, preceding subsets of K,V have these weights.
    weights = (1/3, 1/6, 1/6, 1/3)
    joint = [[fsum(w*table[4*i+j][v] for j, w in enumerate(weights)) for v in range(8)]
             for i in range(8)]
    inner = binding.split(joint)
    terms = {label+"_"+d: inner[c+d] for label, c in zip(ROUTES, binding.PARTS, strict=True)
             for d in binding.PARTS}
    for d in binding.PARTS:
        if not isclose(fsum(terms[label+"_"+d] for label in ROUTES), outer["R"+d], abs_tol=1e-8):
            raise ValueError("Nested allocation did not recover remainder contribution")
    near, far, later = (terms[k+"_V"] for k in ROUTES)
    cue = near+far
    direct = outer["KV"]+cue
    return dict(**terms, cue=cue, later=later, cue_minus_later=cue-later, near_minus_far=near-far,
                direct=direct, direct_minus_rest=2*direct-outer["total"], total=outer["total"],
                KV=outer["KV"], RV=outer["RV"])


def evaluate(row, prior):
    by_id = []
    for sample, original in zip(row["mixed"], prior["tables"]["slot"], strict=True):
        output = {}
        for measure in binding.MEASURES:
            full = complete(original[measure], sample[measure])
            for key, value in decompose(full).items():
                output[measure+"_"+key] = value
        by_id.append(output)
    if len(by_id) != 2:
        raise ValueError("Need both queries")
    return {k: (by_id[0][k]+by_id[1][k])/2 for k in by_id[0]}


def summarize(cases, model, cohort, seed):
    by_text = defaultdict(list)
    records = []
    expected, views = {"blocks": (17, 1), "type": (20, 2)}[cohort]
    for item, group, observations in cases:
        if observations.keys() != set(token_reuse.CASES):
            raise ValueError("Missing printed form")
        pieces = list(observations.values())
        row = {k: fmean(a[k] for a in pieces) for k in pieces[0]}
        records.append(dict(model=model, cohort=cohort, item=item, group=group, **row))
        by_text[group].append(row)
    if len(by_text) != expected or any(len(v) != views for v in by_text.values()):
        raise ValueError("Unpaired words or fonts")
    effects = []
    for key in sorted(row):
        means = [fmean(t[key] for t in by_text[g]) for g in sorted(by_text)]
        vector = [0. if abs(v) < 1.e-12 else v for v in means]
        effects.append(dict(model=model, cohort=cohort, term=key, primary=key in PRIMARY, **paired(vector, seed)))
    return records, effects


def adjust(effects, models):
    selected = [r for r in effects if r["primary"]]
    keys = {(r["model"], r["cohort"], r["term"]) for r in selected}
    if len(selected) != len(keys) or keys != {(m, c, k) for m in models for c in ("blocks", "type") for k in PRIMARY}:
        raise ValueError("Incomplete family")
    for r, p in zip(selected, holm([r["sign_p"] for r in selected]), strict=True):
        r["p_holm"] = p
    return effects
