#!/usr/bin/env python3
"""Check which spelling substitutions drove whole-word gains on the two mini manifests."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import benchmark_checked_mini as bench
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.target_spelling import occurrences
from ocr_mech.report.evidence_tables import MODELS, write_table


def substitution(span):
    a, b = span["prior"], span["visible"]
    changes = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if a == b:
        return None
    if len(changes) != 1 or len(a) != len(b):
        raise ValueError("Not a single-letter substitution")
    i, x, y = changes[0]
    group = "other"
    if (x, y) == ("e", "c"):
        group = "e_to_c"
    elif {x, y} <= set("ceo"):
        group = "other_ceo"
    return group, (x, y), i in (0, len(a) - 1)


def stratify(rows, predictions):
    counts, pages, kinds = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for r in rows:
        pred = predictions[r["sample_id"]]
        for span in r["spans"]:
            label = substitution(span)
            if label is None:
                continue
            group, direction, edge = label
            for method, text in pred.items():
                full = bool(occurrences(text, span["visible"]))
                prior = bool(occurrences(text, span["prior"]))
                for name in ("all", group, "edge" if edge else "internal"):
                    key = name, method
                    tally = counts[key]
                    pages[key].add(r["group_id"])
                    kinds[key].add(direction)
                    tally.update(n=1, whole=full, both=full and prior, only=full and not prior,
                                 prior_only=prior and not full, neither=not full and not prior)
                    for old in ("original", "spaced"):
                        before = bool(occurrences(pred[old], span["visible"]))
                        tally[old + "_gains"] += full and not before
                        tally[old + "_losses"] += before and not full
    for (group, method), t in counts.items():
        for old in ("original", "spaced"):
            base = counts[group, old]
            if t["whole"] != base["whole"] + t[old + "_gains"] - t[old + "_losses"]:
                raise ValueError("Whole-word counts disagree")
        yield dict(group=group, method=method, pages=len(pages[group, method]),
                   types=len(kinds[group, method]), **t, rate=t["whole"] / t["n"])


def run(args):
    cfg = load_config(args.config)
    inputs = {str(args.config): digest(args.config), __file__: digest(__file__)}
    output = []
    for split in bench.SPLITS:
        rows, cases = bench.roster(Path(cfg["bench_root"]), inputs, split)
        matched = [(r, c) for r, c in zip(rows, cases, strict=True) if r["source"] == "chaos_bench_block"]
        counts = Counter(x[0] for r, _ in matched for s in r["spans"]
                         if (x := substitution(s)) is not None)
        if counts != dict(zip(("e_to_c", "other_ceo", "other"),
                              (24, 33, 46) if split == "lock" else (16, 32, 54))):
            raise ValueError("Unexpected distribution of spelling changes")
        print(split, counts)
        if args.plan:
            continue
        folder = args.root / ("checked-dev" if split == "dev" else "checked-direct")
        path = folder / "scores.inputs.json"
        receipt = read(path)
        inputs[str(path)] = digest(path)
        if receipt["split"] != split or receipt["output"] != digest(folder / "scores.csv"):
            raise ValueError("Wrong split or changed scores")
        for model in MODELS:
            predictions = {}
            for r, c in matched:
                f = folder / model / bench.app.PRIMARY / f"{c.index:03d}.json"
                record = read(f)
                info = record["identity"]
                if (receipt["inputs"][str(f)] != digest(f) or info["key"] != c.key
                        or info["image"] != inputs[str(c.path)] or info["model"] != model):
                    raise ValueError("Unmatched reading")
                inputs[str(f)] = receipt["inputs"][str(f)]
                item = bench.contrasts(c.kind, record["result"])
                predictions[c.key] = dict(original=item["original"], spaced=item["spaced"],
                                          checked=item["pred"])
            for t in stratify([r for r, _ in matched], predictions):
                output.append(dict(split=split, model=model, **t))
    if not args.plan:
        print(write_table(output, args.output), args.output)
        save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/spelling-types.csv"))
    parser.add_argument("--plan", action="store_true")
    run(parser.parse_args())
