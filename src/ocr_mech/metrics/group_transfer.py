"""Transport a single key/value group chosen with a blank image to OCR decisions on real pixels."""

from collections import defaultdict
from statistics import fmean

from .cache_groups import interaction
from .paired_blocks import holm
from .spelling_history import paired
from .token_reuse import CASES


PRIMARY = ("logit_selected", "logit_over_sibling", "logit_over_next", "logit_contribution")
SITES = ("selected", "sibling", "next", "all", "without")
PANELS = ("blocks", "type", "extra")


def treatments(names, selected):
    address = names[selected]
    family = sorted(p for p in names.values() if p[0] == address[0])
    if len(family) < 2 or len(names) != len(set(names.values())):
        raise ValueError("Missing distinct comparison groups")
    sibling = family[(family.index(address)+1) % len(family)]
    every = set(names.values())
    return dict(selected=(0, {address}), sibling=(0, {sibling}), next=(1, {address}),
                all=(0, every), without=(0, every-{address}))


def effects(obs):
    if set(obs) != set(SITES):
        raise ValueError("Missing or duplicate condition")
    out = {}
    for m in ("logit", "choice", "mass"):
        values = {t: interaction([row[m] for row in obs[t]]) for t in SITES}
        values.update(over_sibling=values["selected"]-values["sibling"],
                      over_next=values["selected"]-values["next"],
                      contribution=values["all"]-values["without"])
        out.update({m+"_"+k: v for k, v in values.items()})
    return out


def summary(records, model, cohort, selected, expected, seed):
    if cohort not in PANELS or not records:
        raise ValueError("Missing transport panel")
    rows, groups = [], defaultdict(list)
    for item, group, data in records:
        if set(data) != set(CASES):
            raise ValueError("Missing image variant")
        values = [effects(t) for t in data.values()]
        avg = {s: fmean(v[s] for v in values) for s in values[0]}
        rows.append(dict(model=model, cohort=cohort, selected=selected, item=item, group=group, **avg))
        groups[group].append(avg)
    if set(groups) != set(expected) or any(len(v) != (1 if cohort == "blocks" else 2) for v in groups.values()):
        raise ValueError("Missing words or font pairs")
    tests = []
    for term in sorted(rows[0].keys()-{"model", "cohort", "selected", "item", "group"}):
        means = [fmean(v[term] for v in groups[k]) for k in sorted(groups)]
        vector = [0. if abs(v) < 1.e-12 else v for v in means]
        tests.append(dict(model=model, cohort=cohort, selected=selected, term=term,
                          primary=term in PRIMARY, **paired(vector, seed)))
    return rows, tests


def adjust(tests, models):
    active = [v for v in tests if v["primary"]]
    keys = {(r["model"], r["cohort"], r["term"]) for r in active}
    if len(active) != len(keys) or keys != {(m, c, k) for m in models for c in PANELS for k in PRIMARY}:
        raise ValueError("Incomplete test family")
    for r, p in zip(active, holm([v["sign_p"] for v in active]), strict=True):
        r["p_holm"] = p
    return tests
