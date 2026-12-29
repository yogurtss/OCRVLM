#!/usr/bin/env python3
"""Compare stable and pooled reference-font choices on previously scored real paragraphs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

import audit_glyph_neighbors as peers
import audit_letter_templates as previous
import audit_matched_letters as matched
from audit_checked_mini import adjusted, batches
import compare_printed_fonts as trial
from compare_printed_fonts import app, METHODS
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


MAIN = "stable"


def combine(info):
    entries = info["geometry_edits"]+info["edits"]
    values = list(info["source"])
    seen = set()
    for e in entries:
        i = e["index"]
        if i in seen or values[i] != e["old"] or e["new"] == e["old"]:
            raise ValueError("Inconsistent paragraph edits")
        seen.add(i)
        values[i] = e["new"]
    if "".join(values) != info["pred"]:
        raise ValueError("Unreported letter change")
    return dict(pred=info["pred"], edits=sorted(entries, key=lambda e: e["index"]),
                refused=info["refused"])


def evaluate(args, cfg, inputs, part, model, paths, checked):
    prior = read(checked(args.root/"word-fit"/part/(model+".json")))
    if prior.keys() != paths.keys():
        raise ValueError("Wrong set of source images")
    dest = args.output/part/(model+".json")
    engine = app.FontCheck(args.fonts, *peers.tokenizers(cfg, model))
    records = read(dest) if args.cached else {}
    for i, (key, path) in enumerate(paths.items(), 1):
        checked(path)
        entries, saved = {}, {}
        with Image.open(path) as image:
            for base in matched.BASES:
                q = prior[key][base]
                source = q["source"]
                if args.cached:
                    observations = records[key][base]["observations"]
                else:
                    if source not in saved:
                        saved[source] = engine.review(image, source, controls=True)
                    observations = saved[source]
                fixed = app.result(observations, "fixed")
                if (fixed["source"], fixed["shaped"], fixed["templated"], fixed["pred"]) != (
                    source, q["before"], q["templates"], q["results"]["word_fit"]["pred"]
                ):
                    raise ValueError("Unexpected change in the fixed font comparison")
                results = {k: combine(app.result(observations, k)) for k in METHODS}
                entries[base] = dict(before=source, source=source, word_fit=fixed["pred"],
                                     results=results, observations=observations)
        if args.cached and entries != records[key]:
            raise ValueError("Mismatch in cached comparisons")
        records[key] = entries
        if i % 100 == 0 or i == len(paths):
            print(part, model, i, len(paths), flush=True)
    if not args.cached:
        save(dest, records)
    inputs[str(dest)] = digest(dest)
    return records


def stability(items, method):
    v = [q["observations"] for q in items]
    f = Counter(q["choices"][method] for q in v)
    note = "masked" if method == "masked" else "main"
    ballots = [q["observations"][note] for q in v]
    return dict(fallback=sum(not q["assured"] for q in ballots) if method in ("stable", "masked") else 0,
                **{k.split(".")[0]: f[k] for k in app.rules.FACES})


def history(args, cfg, inputs, check):
    folder = args.root/"checked"
    guide = read(check(folder/"plan.json"))
    groups = guide["panels"]
    root = Path(cfg["bench_root"])
    rows, paths = {}, {}
    for part, ids in groups.items():
        for row in manifests(args.root, root, part, check):
            key = ids[row["sample_id"]]
            path = check(root/row["image"])
            if digest(path) != key:
                raise ValueError("Mismatched source image")
            record = rows.setdefault(key, dict(row, sample_id=key))
            if any(record.get(k) != row.get(k) for k in ("gt", "spans", "source")):
                raise ValueError("Mismatched label")
            paths[key] = path
    pilot = set(groups["sibling_blocks"].values())
    if (len(paths), len(pilot)) != (876, 103):
        raise ValueError("Missing history")
    summary = []
    for model in MODELS:
        records = evaluate(args, cfg, inputs, "history", model, paths, check)
        for name, keys in [("development", pilot), ("other", rows.keys()-pilot), ("all", rows.keys())]:
            for base in matched.BASES:
                for method in METHODS:
                    stats = previous.archive(rows, records, keys, base, method)
                    fonts = stability((records[k][base] for k in keys), method)
                    summary.append(dict(model=model, subset=name, reference=base, method=method,
                                        **stats, **fonts))
    return dict(history=summary)


def mini(args, cfg, inputs, check):
    upstream = upstream_pairs(args.upstream_root)
    scores, targets = [], []
    for split in ("lock", "dev"):
        files = {}
        rows, cases = peers.bench.roster(Path(cfg["bench_root"]), files, split)
        for f in files:
            check(Path(f))
        paths = {c.key: c.path for c in cases if c.kind == "paragraph"}
        groups = batches(rows, cases, set(), paragraphs=True)
        comparisons = []
        for model in MODELS:
            records = evaluate(args, cfg, inputs, split, model, paths, check)
            for base in matched.BASES:
                items = {k: u[base] for k, u in records.items()}
                for method in METHODS:
                    keys = dict(split=split, reference=base, method=method, model=model)
                    totals = peers.word_totals(groups["chaos_bench_block", "paragraph"], items, method)
                    subset = [items[r["sample_id"]] for r in groups["chaos_bench_block", "paragraph"]]
                    targets.append(dict(**keys, **totals, **stability(subset, method)))
                    estimates = {k: dict(original=q["word_fit"], spaced=q["source"],
                                         pred=q["results"][method]["pred"], pp6=0)
                                 for k, q in items.items()}
                    for r in peers.bench.summarize(groups, estimates, model, upstream):
                        r.update(keys)
                        r.pop("pp6_forwards")
                        comparisons.append({k.replace("spaced", "source"): v for k, v in r.items()})
        scores.extend(adjusted(comparisons, 24*len(METHODS)))
    return dict(scores=scores, targets=targets)


def crossed(args, cfg, inputs, check):
    files = {}
    samples = peers.swap.roster(Path(cfg["bench_root"]), args.root/"repeated-spelling", True, files)
    for f in files:
        check(Path(f))
    paths = {p.stem: p for s in samples for p in s["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Missing or duplicate word layout")
    counts, tests = [], []
    for model in MODELS:
        records = evaluate(args, cfg, inputs, "crossed", model, paths, check)
        for start in matched.BASES:
            values = {}
            for method in ("source", "word_fit", *METHODS):
                results, totals = [], Counter()
                for s in samples:
                    trial = {k: records[p.stem][start] for k, p in s["paths"].items()}
                    texts = {k: q[method] if method in ("source", "word_fit") else q["results"][method]["pred"]
                             for k, q in trial.items()}
                    results.append(peers.swap.scoring.indicators(s, texts))
                    totals.update(results[-1])
                values[method] = results
                counts.append(dict(model=model, base=start, method=method, **totals))
            for ref in ("source", "word_fit"):
                for metric in peers.swap.scoring.ENDPOINTS:
                    d = [a[metric]-b[metric] for a, b in zip(values[MAIN], values[ref], strict=True)]
                    tests.append(dict(model=model, base=start, reference=ref, metric=metric,
                                      n=len(d), wins=d.count(1), losses=d.count(-1), net=sum(d),
                                      exact=exchange(d)))
    return dict(crossed=counts, tests=list(adjusted(tests, 24)))


def run(args):
    inputs = {str(p): digest(p) for p in (args.config, __file__, previous.__file__, peers.__file__,
                                          matched.__file__, peers.swap.scoring.__file__)}
    trial.sources(args, inputs)
    check = matched.checked_input(args.root/"word-fit"/(args.stage+".inputs.json"), inputs)
    check(args.fonts/app.rules.REFERENCE)
    check(args.config)
    fn = dict(history=history, mini=mini, crossed=crossed)[args.stage]
    tables = fn(args, load_config(args.config), inputs, check)
    outputs = {}
    for k, rows in tables.items():
        path = args.output/(k+".csv")
        print(write_table(rows, path), path)
        outputs[k] = digest(path)
    log = args.output/(args.stage+".inputs.json")
    receipt = dict(inputs=inputs, outputs=outputs, revisions=REVISIONS, edit_base="source",
                   score_reference="word_fit")
    if args.cached:
        if read(log) != receipt:
            raise ValueError("Cached comparisons differ from earlier results")
    else:
        save(log, receipt)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/paragraph-fonts"))
    cli.add_argument("--fonts", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=("history", "crossed", "mini"), required=True)
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())
