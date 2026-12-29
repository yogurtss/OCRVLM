#!/usr/bin/env python3
"""Evaluate one added visual check. Reuse exactly the completed geometry study's two starting texts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

import audit_glyph_neighbors as peers
import audit_matched_letters as matched
from audit_checked_mini import adjusted, batches
import read_letter_templates as app
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


MAIN = app.rules.PRIMARY
TESTS = (MAIN, *app.rules.CONTROLS)


def evaluate(args, cfg, templates, inputs, part, model, paths, checked):
    file = checked(args.root/"letter-geometry"/part/(model+".json"))
    previous = read(file)
    if previous.keys() != paths.keys():
        raise ValueError("Wrong set of source images")
    dst = args.output/part/(model+".json")
    tok, limit = peers.tokenizers(cfg, model)
    records = {}
    for i, (key, path) in enumerate(paths.items(), 1):
        checked(path)
        with Image.open(path) as im:
            image = im.convert("RGB")
        local, entries = {}, {}
        for start in matched.BASES:
            q = previous[key][start]
            before, prior = q["before"], q["results"]["shape"]
            pair = before, prior["pred"]
            if pair not in local:
                local[pair] = app.review(image, before, prior, tok, limit, templates, controls=True)
            entries[start] = dict(source=before, before=prior["pred"], results=local[pair])
        records[key] = entries
        if i % 100 == 0 or i == len(paths):
            print(part, model, i, "of", len(paths), flush=True)
    save(dst, records)
    inputs[str(dst)] = digest(dst)
    return records


def archive(rows, data, keys, base, method):
    total = Counter(n=0, changed=0, accepted=0, refused=0, changed_full=0, better=0, worse=0, saved=0)
    targets, entries = [], {}
    for key in sorted(keys):
        row, item = rows[key], data[key][base]
        entries[key] = item
        q = item["results"][method]
        orig, final = item["before"], q["pred"]
        total.update(n=1, changed=orig != final, accepted=len(q["edits"]), refused=q["refused"])
        if row["source"] == "chaos_bench_block":
            targets.append(row)
        elif orig != final:
            gain = distance(row["gt"], orig)-distance(row["gt"], final)
            total.update(changed_full=1, better=gain > 0, worse=gain < 0, saved=gain)
    return dict(total, target_images=len(targets), **peers.word_totals(targets, entries, method))


def history(args, cfg, templates, inputs, check):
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
        records = evaluate(args, cfg, templates, inputs, "history", model, paths, check)
        for name, keys in [("development", pilot), ("other", rows.keys()-pilot), ("all", rows.keys())]:
            for base in matched.BASES:
                for method in TESTS:
                    stats = archive(rows, records, keys, base, method)
                    summary.append(dict(model=model, subset=name, reference=base, method=method, **stats))
    return dict(history=summary)


def mini(args, cfg, templates, inputs, check):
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
            records = evaluate(args, cfg, templates, inputs, split, model, paths, check)
            for base in matched.BASES:
                items = {k: u[base] for k, u in records.items()}
                for method in TESTS:
                    keys = dict(split=split, reference=base, method=method, model=model)
                    totals = peers.word_totals(groups["chaos_bench_block", "paragraph"], items, method)
                    targets.append(dict(**keys, **totals))
                    estimates = {k: dict(original=q["before"], spaced=q["source"],
                                         pred=q["results"][method]["pred"], pp6=0)
                                 for k, q in items.items()}
                    for r in peers.bench.summarize(groups, estimates, model, upstream):
                        r.update(keys)
                        r.pop("pp6_forwards")
                        comparisons.append({k.replace("spaced", "source"): v for k, v in r.items()})
        scores.extend(adjusted(comparisons, 24*len(TESTS)))
    return dict(scores=scores, targets=targets)


def crossed(args, cfg, templates, inputs, check):
    files = {}
    samples = peers.swap.roster(Path(cfg["bench_root"]), args.root/"repeated-spelling", True, files)
    for f in files:
        check(Path(f))
    paths = {p.stem: p for s in samples for p in s["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Missing or duplicate word layout")
    counts, tests = [], []
    for model in MODELS:
        records = evaluate(args, cfg, templates, inputs, "crossed", model, paths, check)
        for start in matched.BASES:
            values = {}
            for method in ("source", "before", *TESTS):
                results, totals = [], Counter()
                for s in samples:
                    trial = {k: records[p.stem][start] for k, p in s["paths"].items()}
                    texts = {k: q[method] if method in ("source", "before") else q["results"][method]["pred"]
                             for k, q in trial.items()}
                    results.append(peers.swap.scoring.indicators(s, texts))
                    totals.update(results[-1])
                values[method] = results
                counts.append(dict(model=model, base=start, method=method, **totals))
            for ref in ("source", "before"):
                for metric in peers.swap.scoring.ENDPOINTS:
                    d = [a[metric]-b[metric] for a, b in zip(values[MAIN], values[ref], strict=True)]
                    tests.append(dict(model=model, base=start, reference=ref, metric=metric,
                                      n=len(d), wins=d.count(1), losses=d.count(-1), net=sum(d),
                                      exact=exchange(d)))
    return dict(crossed=counts, tests=list(adjusted(tests, 24)))


def run(args):
    modules = [__file__, args.config, args.font, app.__file__, app.rules.__file__, app.shape.__file__,
               app.rules.glyph_neighbors.__file__, app.rules.letter_geometry.__file__, matched.__file__,
               peers.__file__, peers.swap.scoring.__file__]
    inputs = {str(p): digest(p) for p in modules}
    receipt = args.root/"letter-geometry"/(args.stage+".inputs.json")
    checked = matched.checked_input(receipt, inputs)
    checked(args.font)
    checked(args.config)
    fn = dict(history=history, crossed=crossed, mini=mini)[args.stage]
    result = fn(args, load_config(args.config), app.rules.Templates(args.font), inputs, checked)
    outputs = {}
    for name, table in result.items():
        path = args.output/(name+".csv")
        print(write_table(table, path), path)
        outputs[name] = digest(path)
    save(args.output/(args.stage+".inputs.json"),
         dict(inputs=inputs, outputs=outputs, revisions=REVISIONS, reference="shape"))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/letter-templates"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=("history", "crossed", "mini"), required=True)
    run(cli.parse_args())
