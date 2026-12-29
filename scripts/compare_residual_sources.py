#!/usr/bin/env python3
"""Give all six transcript sources the same alignment and residual checks on the original pixels."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

import compare_equal_review as equal
import read_word_residual as app
from audit_checked_mini import adjusted, batches
from audit_matched_letters import checked_input
from benchmark_frozen_mini import fingerprint
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import marked_letter as letters
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


def finish(path, initial, word_fit, reader, align):
    tok, limit = reader.tok, reader.limit
    advance = app.prior.prior
    with Image.open(path) as image:
        width = advance.review(image, initial, word_fit, reader.templates, reader.engine, tok, limit)
        before = width["results"][advance.rules.MAIN]["pred"]
        obs = dict(layout=None, registered=[], initial=[])
        if app.prior.allowed(tok, limit, initial):
            obs = align.observe(image, initial)
        name = app.rules.REFERENCE
        step = app.prior.review(initial, before, obs, tok, limit, (name,))["results"][name]
        tests = app.rules.observe(image, obs, align, step["edits"]) if step["edits"] else []
        method = app.rules.MAIN
        answer = app.decide(initial, before, step, obs, tests, tok, limit, (method,))[method]
    return dict(before=initial, word_fit=word_fit, advance=before, registered=step["pred"], pred=answer["pred"])


def reference(item):
    return dict(before=item["source"], advance=item["before"],
                registered=item["results"][app.rules.REFERENCE]["pred"],
                pred=item["results"][app.rules.MAIN]["pred"])


def verify(rows, primary):
    if set(rows) != set(equal.READERS) or set(primary) != set(equal.PRIMARY):
        raise ValueError("Missing transcript sources")
    for name in equal.PRIMARY:
        if not reference(primary[name]).items() <= rows[name].items():
            raise ValueError("Incorrect transcript trajectory")


def positions(samples, records, model):
    metrics, tests, by_method = [], [], {}
    for name in equal.READERS:
        counts = Counter()
        by_method[name] = []
        for sample in samples:
            texts = {v: records[p.stem][name]["pred"] for v, p in sample["paths"].items()}
            case = equal.swap.scoring.indicators(sample, texts)
            counts.update(case)
            by_method[name].append(case)
        metrics.append(dict(model=model, method=name, **counts))
    for ref, name in equal.TESTS:
        for metric in equal.swap.scoring.ENDPOINTS:
            d = [x[metric]-y[metric] for x, y in zip(by_method[name], by_method[ref], strict=True)]
            tests.append(dict(model=model, method=name, reference=ref, metric=metric, n=len(d),
                              wins=d.count(1), losses=d.count(-1), net=sum(d), exact=exchange(d)))
    return metrics, tests


def run(args):
    part = args.stage
    crossed = part == "crossed"
    source = args.root/"equal-review"/part
    parent = args.root/"word-residual"
    output = args.output/part
    inputs = {}
    first = checked_input(source/"inputs.json", inputs)
    earlier = checked_input(parent/("crossed.inputs.json" if crossed else "mini.inputs.json"), inputs)
    for p in [args.config, args.font, equal.__file__]:
        first(p)
    for p in [args.config, args.font, args.alternative, app.__file__, app.rules.__file__]:
        earlier(p)
    modules = (app, app.prior, app.prior.prior, app.rules, app.rules.prior, app.rules.print_alignment,
               app.prior.prior.rules, equal.repair, equal, letters, letters.nearby, equal.swap.scoring)
    code = {str(p): digest(p) for p in [__file__, args.font, args.alternative, args.config,
                                         *(m.__file__ for m in modules)]}
    inputs.update(code)
    protocol = fingerprint(code)
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    if crossed:
        samples = equal.swap.roster(root, args.root/"repeated-spelling", True, inputs)
        files = {path.stem: path for sample in samples for path in sample["paths"].values()}
        if len(files) != 120:
            raise ValueError("Expected four versions of each of 30 paragraphs")
    else:
        rows, cases = equal.repair.bench.roster(root, inputs, part)
        files = {c.key: c.path for c in cases if c.kind == "paragraph"}
        groups = batches(rows, cases, set(), paragraphs=True)
        units, labels = equal.location.roster(root, part, inputs)
        marked = [r for r, _ in units]
        upstream = upstream_pairs(args.upstream_root)
    for path in files.values():
        first(path)
        earlier(path)
    pure = equal.repair.Paragraph(args.font, equal.Codepoints(), float("inf"))
    align = app.rules.prior.Registered([args.font, args.alternative])
    shared = None
    scores, tests, words, chars = [], [], [], []
    for m in MODELS:
        initial = read(first(source/(m+".json")))
        prior = read(earlier(parent/part/(m+".json")))
        if files.keys() != initial.keys() or files.keys() != prior.keys():
            raise ValueError("Transcript and image keys disagree")
        _, _, engine = equal.engines(args, cfg, m)
        records = {}
        for i, (k, path) in enumerate(files.items(), 1):
            records[k] = {}
            for name in equal.READERS:
                old = initial[k][name]
                independent = name in equal.PP6
                reader = pure if independent else engine
                identity = dict(protocol=protocol, model="pp6" if independent else m,
                                image=inputs[str(path)], initial=old["before"], word_fit=old["pred"])
                key = fingerprint(identity)
                log = args.output/"readings"/key[:2]/(key+".json")

                def generate(p=path, r=reader, row=old):
                    return finish(p, row["before"], row["pred"], r, align)

                records[k][name] = memo(log, identity, generate, args, inputs)
            verify(records[k], prior[k])
            if i % 25 == 0 or i == len(files):
                print(m, part, i, "of", len(files), flush=True)
        shared = equal.check_shared(shared, records)
        if crossed:
            a, b = positions(samples, records, m)
            scores.extend(a)
            tests.extend(b)
        else:
            scores.extend(equal.paired(groups, records, upstream, part, m))
            values = {k: {name: records[k][name]["pred"] for name in equal.READERS} for k in labels}
            pairs = [(n, n) for n in equal.READERS] + equal.TESTS
            for item in letters.nearby.evaluate(marked, labels, values, pairs):
                words.append(dict(model=m, split=part, **item))
            for item in letters.summarize(marked, labels, values, equal.READERS):
                chars.append(dict(model=m, split=part, **item))
        path = output/(m+".json")
        save(path, records)
        inputs[str(path)] = digest(path)
    if crossed:
        tables = dict(scores=scores, tests=adjusted(tests, 48))
    else:
        tables = dict(scores=adjusted(scores, 96), words=letters.nearby.adjusted(words, 24), letters=chars)
    results = {}
    for name, data in tables.items():
        path = output/(name+".csv")
        print(write_table(data, path), path)
        results[name] = digest(path)
    save(output/"inputs.json", dict(inputs=inputs, outputs=results, protocol=protocol, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("lock", "dev", "crossed"), required=True)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/residual-sources"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())
