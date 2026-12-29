#!/usr/bin/env python3
"""Check letter geometry without repeating generation or choosing a policy by dataset."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import audit_matched_letters as prior
from audit_checked_mini import adjusted, batches
import read_shape_check as app
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


BASES = prior.BASES
MAIN = "shape"
ALTERNATIVES = ("best", "relative")
TESTS = ("matched", "width", "height", "runs", MAIN, "peers_shape", *ALTERNATIVES)


def selections(item, banks):
    """All geometry controls start from the same observations and word alignments."""
    accepted = [e for e in item["offers"] if app.match.keep(e, app.match.PRIMARY)]
    bank = banks[0]
    tests = [(e, app.geometry.compare(bank, e["old"], e["new"])) for e in accepted]
    options = {k: [e for e, criteria in tests if criteria[k]] for k in ("width", "height", "runs", MAIN)}
    options["matched"] = accepted
    options["peers_shape"] = [e for e in item["offers"]
                              if app.geometry.compare(bank, e["old"], e["new"])[MAIN]]
    if options[MAIN] != app.supported(bank, item["offers"]):
        raise ValueError("Geometry filter disagrees with the reader")
    for i, other in enumerate(banks[1:], 1):
        options[f"other_{i}"] = app.supported(other, item["offers"])
    return options


def budget(options):
    """Match the total number of edits on the fold, with no access to page or task labels."""
    count = sum(len(q[MAIN]) for q in options.values())
    pool = [(key, e) for key, q in options.items() for e in q["matched"]]
    if len(pool) < count:
        raise ValueError("Accepted more changes than were offered")
    for name in ALTERNATIVES:
        def strength(pair):
            e = pair[1]
            if name == "best":
                return e["best"]
            return (e["best"]-e["native"])/(1-e["native"])

        for q in options.values():
            q[name] = []
        for key, e in sorted(pool, key=strength, reverse=True)[:count]:
            options[key][name].append(e)
        for q in options.values():
            q[name].sort(key=lambda e: e["index"])


def apply(records, banks, tok):
    output = {k: {} for k in records}
    for base in BASES:
        options = {k: selections(v[base], banks) for k, v in records.items()}
        budget(options)
        for key, q in options.items():
            old = records[key][base]
            decisions = {m: app.match.prior.apply(old["before"], edits, *tok) for m, edits in q.items()}
            if decisions["matched"] != old["results"]["matched"]:
                raise ValueError("Earlier correction changed")
            output[key][base] = dict(old, results=decisions)
    return output


def history(args, cfg, banks, inputs):
    source = args.root/"checked"
    check = prior.checked_input(source/"inputs.json", inputs)
    panels = read(check(source/"plan.json"))["panels"]
    examples = {}
    siblings = set(panels["sibling_blocks"].values())
    root = Path(cfg["bench_root"])
    for group, ids in panels.items():
        for r in manifests(args.root, root, group, check):
            key = ids[r["sample_id"]]
            if digest(check(root/r["image"])) != key:
                raise ValueError("Unmatched source image")
            entry = examples.setdefault(key, dict(r, sample_id=key))
            if any(r.get(k) != entry.get(k) for k in ("gt", "spans", "source")):
                raise ValueError("Mismatched repeated label")
    if (len(examples), len(siblings)) != (876, 103):
        raise ValueError("Missing paragraphs")
    parent = args.root/"matched-letters"
    verified = prior.checked_input(parent/"history.inputs.json", inputs)
    stats = []
    for model in MODELS:
        data = read(verified(parent/"history"/(model+".json")))
        if data.keys() != examples.keys():
            raise ValueError("Incomplete historical observations")
        result = apply(data, banks, prior.previous.tokenizers(cfg, model))
        file = args.output/"history"/(model+".json")
        save(file, result)
        inputs[str(file)] = digest(file)
        groups = (("development", siblings), ("other", examples.keys()-siblings), ("all", examples.keys()))
        for name, keys in groups:
            for base in BASES:
                for method in next(iter(result.values()))[base]["results"]:
                    row = prior.archive_stats(examples.values(), result, keys, base, method)
                    stats.append(dict(model=model, subset=name, reference=base, method=method, **row))
    return dict(history=stats)


def mini(args, cfg, banks, inputs):
    bench = prior.previous.bench
    upstream = upstream_pairs(args.upstream_root)
    parent = args.root/"matched-letters"
    verified = prior.checked_input(parent/"mini.inputs.json", inputs)
    scores, targets = [], []
    for split in ("lock", "dev"):
        files = {}
        rows, cases = bench.roster(Path(cfg["bench_root"]), files, split)
        for path in files:
            verified(Path(path))
        groups = batches(rows, cases, set(), paragraphs=True)
        comparisons = []
        for model in MODELS:
            data = read(verified(parent/split/(model+".json")))
            if data.keys() != {c.key for c in cases if c.kind == "paragraph"}:
                raise ValueError("Wrong set of mini regions")
            records = apply(data, banks[:1], prior.previous.tokenizers(cfg, model))
            path = args.output/split/(model+".json")
            save(path, records)
            inputs[str(path)] = digest(path)
            for base in BASES:
                observations = {k: r[base] for k, r in records.items()}
                for method in TESTS:
                    info = dict(model=model, split=split, reference=base, method=method)
                    counts = prior.previous.word_totals(groups["chaos_bench_block", "paragraph"],
                                                       observations, method)
                    targets.append(dict(**info, **counts))
                    estimates = {k: dict(original=r["before"], spaced=r["results"]["matched"]["pred"],
                                         pred=r["results"][method]["pred"], pp6=0)
                                 for k, r in observations.items()}
                    for r in bench.summarize(groups, estimates, model, upstream):
                        r.pop("pp6_forwards")
                        r.update(info)
                        comparisons.append({k.replace("spaced", "matched"): v for k, v in r.items()})
        scores.extend(adjusted(comparisons, 24*len(TESTS)))
    return dict(scores=scores, targets=targets)


def crossed(args, cfg, banks, inputs):
    parent = args.root/"matched-letters"
    verified = prior.checked_input(parent/"crossed.inputs.json", inputs)
    swap = prior.previous.swap
    files = {}
    samples = swap.roster(Path(cfg["bench_root"]), args.root/"repeated-spelling", True, files)
    for p in files:
        verified(Path(p))
    scores, tests = [], []
    for model in MODELS:
        records = read(verified(parent/"crossed"/(model+".json")))
        if {p.stem for s in samples for p in s["paths"].values()} != records.keys():
            raise ValueError("Different word swap observations")
        data = apply(records, banks[:1], prior.previous.tokenizers(cfg, model))
        path = args.output/"crossed"/(model+".json")
        save(path, data)
        inputs[str(path)] = digest(path)
        for base in BASES:
            trials = {}
            for method in ("before", *TESTS):
                values, totals = [], Counter()
                for s in samples:
                    pair = {k: data[p.stem][base] for k, p in s["paths"].items()}
                    texts = {k: q["before"] if method == "before" else q["results"][method]["pred"]
                             for k, q in pair.items()}
                    values.append(swap.scoring.indicators(s, texts))
                    totals.update(values[-1])
                trials[method] = values
                scores.append(dict(model=model, base=base, method=method, **totals))
            for ref in ("before", "matched"):
                for metric in swap.scoring.ENDPOINTS:
                    d = [v[metric]-u[metric] for v, u in zip(trials[MAIN], trials[ref], strict=True)]
                    tests.append(dict(model=model, base=base, reference=ref, metric=metric,
                                      n=len(d), wins=d.count(1), losses=d.count(-1),
                                      net=sum(d), exact=exchange(d)))
    return dict(crossed=scores, tests=list(adjusted(tests, 24)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/letter-geometry"))
    parser.add_argument("--font", type=Path, required=True, help="Use the same font as in the matched study")
    parser.add_argument("--other", type=Path, action="append", default=[])
    parser.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    stages = dict(history=history, mini=mini, crossed=crossed)
    parser.add_argument("--stage", choices=stages, required=True)
    args = parser.parse_args()
    if args.other and args.stage != "history":
        parser.error("Alternate geometry filters are evaluated on the historical panel")
    paths = [args.font, *args.other]
    if len(set(map(digest, paths))) != len(paths):
        parser.error("Expected different font files")
    sources = {str(p): digest(p) for p in (*paths, args.config, __file__, prior.__file__,
                                           app.__file__, app.geometry.__file__)}
    receipt = args.root/"matched-letters"/(args.stage+".inputs.json")
    if read(receipt)["inputs"][str(args.font)] != sources[str(args.font)]:
        raise ValueError("Different base font")
    result = stages[args.stage](args, load_config(args.config), list(map(app.geometry.alphabet, paths)), sources)
    outputs = {}
    for name, rows in result.items():
        path = args.output/(name+".csv")
        print(write_table(rows, path), path)
        outputs[name] = digest(path)
    save(args.output/(args.stage+".inputs.json"),
         dict(inputs=sources, outputs=outputs, fonts=list(map(str, paths)), revisions=REVISIONS))
