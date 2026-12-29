#!/usr/bin/env python3
"""Keep marginal readings fixed and pair them within the same spelling across forms."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import probe_letter_clipping as probe
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.report.evidence_tables import MODELS, write_table


EXAMPLES = {"main", "memory", "magnetic", "most", "working"}


def select(items):
    distinct, more_ink, forms = {}, [], defaultdict(dict)
    for r in sorted(items, key=lambda item: item["stamp"]):
        word = r["gt"]
        if word[0] not in "mw":
            continue
        forms[word].setdefault(r["group"], r)
        if word.lower() not in EXAMPLES:
            distinct.setdefault(word, r)
        if r["geometry"]["far_removed"] >= r["geometry"]["removed"]:
            more_ink.append(r)
    repeated = [list(g.values()) for g in forms.values() if len(g) > 1]
    return dict(distinct=list(distinct.values()), far_more=more_ink), repeated


def match(pairs):
    """For one spelling, leave the same crop out of the cross-form control."""
    n = len(pairs)
    if n < 2:
        raise ValueError("Need at least two different forms")
    left, right = map(sum, zip(*pairs, strict=True))
    joint = sum(a and b for a, b in pairs)
    return dict(vlm=left, pp6=right, joint=joint, same=joint/n,
                different=(left*right - joint)/(n*(n-1)), n=n)


def repeated_pairs(groups, view):
    if not groups:
        raise ValueError("No repeated spelling")
    values = [match([(r[view]["vlm"], r[view]["pp6"]) for r in g]) for g in groups]
    totals = {k: sum(v[k] for v in values) for k in ("n", "vlm", "pp6", "joint")}
    means = {k: fmean(v[k] for v in values) for k in ("same", "different")}
    weighted = {"per_crop_"+k: sum(v[k] * v["n"] for v in values) / totals["n"] for k in means}
    return dict(view=view, words=len(groups), **totals, **means, **weighted,
                greater=sum(r["same"] > r["different"] for r in values),
                lower=sum(r["same"] < r["different"] for r in values))


def counts(group):
    by_page = Counter()
    for r in group:
        by_page[r["group"]] += int(r["near"]["joint"]) - int(r["far"]["joint"])
    count = {v: sum(r[v]["joint"] for r in group) for v in probe.VIEWS}
    return dict(n=len(group), pages=len(by_page), words=len({r["gt"] for r in group}), **count,
                gain=sum(by_page.values()), min_without_page=sum(by_page.values()) - max(by_page.values()),
                exact=exchange(by_page.values()))


def load(options, files):
    params = load_config(options.config)
    receipt = options.source / "effects.inputs.json"
    details = read(receipt)
    inputs = details["inputs"]
    score = receipt.with_name("effects.csv")
    files.update({str(f): digest(f) for f in (receipt, score, __file__)})
    if (files[str(score)] != details["output"] or
            any(digest(k) != v for k, v in inputs.items())):
        raise ValueError("Mismatched readings or configuration")
    items = list(probe.fields(Path(params["bench_root"]), options.archive))
    if probe.fingerprint([r for r, _ in items]) != read(probe.PIN)["roster"]:
        raise ValueError("Different spelling set")
    for r, im in items:
        _, geometry = probe.views(im, len(r["gt"]))
        for model in MODELS:
            path = options.source / model / (r["stamp"] + ".json")
            obj = read(path)
            if (digest(path) != inputs[str(path)] or obj["identity"]["stamp"] != r["stamp"]
                    or obj["identity"]["geometry"] != geometry):
                raise ValueError("Different image or strip geometry")
            stats = {k: probe.outcomes(r["gt"], obj["views"][k]) for k in probe.VIEWS}
            yield model, dict(**r, **stats, geometry=geometry)


def run(args):
    inputs, data = {}, defaultdict(list)
    for m, r in load(args, inputs):
        data[m].append(r)
    comparisons, pairs = [], []
    for model in MODELS:
        groups, repeated = select(data[model])
        for name, group in groups.items():
            comparisons.append(dict(model=model, subset=name, **counts(group)))
        for view in probe.VIEWS:
            pairs.append(dict(model=model, **repeated_pairs(repeated, view)))
    values = [r.pop("exact") for r in comparisons]
    for r, p, q in zip(comparisons, values, holm(values), strict=True):
        r.update(p=float(p), p_holm=float(q))
    outputs = {}
    for stem, values in (("controls", comparisons), ("pairs", pairs)):
        path = args.output / (stem + ".csv")
        print(write_table(values, path), path)
        outputs[stem] = digest(path)
    save(args.output / "inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--archive", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    cli.add_argument("--source", type=Path, default=Path("runs/evidence/letter-clipping"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/same-spelling"))
    run(cli.parse_args())
