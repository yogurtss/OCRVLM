#!/usr/bin/env python3
"""Run the two registered-word budgets and their paired controls directly from mini images."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from PIL import Image
import torch

import audit_spelling_neighbors as notes
import benchmark_ocr_repair as repair
from probe_spaced_blocks import memo
import read_registered as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import marked_letter, omni_upstream
from ocr_mech.report.evidence_tables import MODELS, write_table


bench = repair.bench
NAME = {"single": "registered_single", "combined": "registered_checked"}
STAGES = ("source", "word_fit", "advance", "standalone", "pred")
CONTRASTS = (("source", "pred"), ("source", "standalone"), ("word_fit", "pred"), ("advance", "pred"))


def check(image, source, initial, registration):
    earlier = initial.review(image, source)
    width = app.prior.review(image, source, earlier["pred"], initial.templates, initial.engine,
                             initial.tok, initial.limit)
    advance = width["results"][app.prior.rules.MAIN]["pred"]
    observations = dict(layout=None, registered=[], initial=[])
    if app.allowed(initial.tok, initial.limit, source):
        observations = registration.observe(image, source)
    output = app.review(source, advance, observations, initial.tok, initial.limit,
                        (app.rules.MAIN, app.rules.ALONE))["results"]
    return dict(source=source, word_fit=earlier["pred"], advance=advance,
                standalone=output[app.rules.ALONE]["pred"], **output[app.rules.MAIN])


def review(case, raw, initial, registration):
    if case.kind != "paragraph":
        return {name: dict.fromkeys(STAGES, raw[field]) for name, field in repair.BASES.items()}
    with Image.open(case.path) as image:
        readings = {s: check(image, s, initial, registration)
                    for s in dict.fromkeys(raw[k] for k in repair.BASES.values())}
    return {name: readings[raw[field]] for name, field in repair.BASES.items()}


def positions(rows, labels, data, model):
    """Position annotations are read only for assessment, after transcription is complete."""
    names = [name+"_"+stage for name in NAME for stage in STAGES]
    pairs = [(m, m) for m in names]
    pairs.extend((arm+"_"+a, arm+"_"+b) for a, b in CONTRASTS for arm in NAME)
    texts = {k: {m+"_"+s: data[k][m][s] for m in NAME for s in STAGES} for k in labels}
    words = [dict(model=model, **r) for r in marked_letter.nearby.evaluate(rows, labels, texts, pairs)]
    letters = [dict(model=model, **r) for r in marked_letter.summarize(rows, labels, texts, names)]
    return words, letters


def table_rows(rows, cases, shared, model, raw, data, upstream):
    paragraphs = repair.audit.batches(rows, cases, set(), paragraphs=True)
    for arm in NAME:
        readings = repair.predictions(raw, data, arm)
        for kind, scores in repair.compare(rows, cases, shared, model, readings, upstream, arm):
            for row in scores:
                if row["scope"] == "paragraph":
                    row["method"] = NAME[arm]
                yield kind, row
        for stage in ("word_fit", "advance"):
            ref = {k: dict(v, original=data[k][arm][stage], spaced=data[k][arm][stage])
                   for k, v in readings.items()}
            for r in bench.summarize(paragraphs, ref, model, upstream):
                if r["spaced"] != r["baseline"] or r["delta"] != r["vs_spaced_delta"]:
                    raise ValueError("Inconsistent paragraph reference")
                r.pop("spaced")
                r["method"] = NAME[arm]
                yield "vs_"+stage, {k: v for k, v in r.items() if not k.startswith("vs_spaced_")}


def provenance(args):
    dependencies = (app, app.prior, app.rules, app.prior.rules, app.rules.print_alignment,
                    repair, repair.app, repair.app.letters, repair.app.match, repair.app.match.prior,
                    repair.app.letters.shape, app.rules.word_fit, app.rules.letter_geometry,
                    app.rules.letter_templates, app.rules.glyph_neighbors, repair.audit,
                    marked_letter, marked_letter.nearby, notes, bench, omni_upstream)
    paths = [__file__, args.font, args.alternative, args.config, *(m.__file__ for m in dependencies)]
    return {str(p): digest(p) for p in paths}


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = provenance(args)
    rows, cases, shared = repair.mini(args, cfg, inputs)
    pairs = omni_upstream.upstream_pairs(args.upstream_root)
    parent = args.from_checked or args.output/"readings"
    opts = Namespace(device=args.device, split=args.split, output=parent,
                     cached=bool(args.cached or args.from_checked))
    registration = app.rules.Registered([args.font, args.alternative])
    if args.plan:
        for m in MODELS:
            print(m, bench.direct.fingerprint(bench.runtime(opts, cfg, m)))
        return
    if not opts.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    pinned = None
    if args.from_checked:
        if args.from_checked.resolve() == args.output.resolve():
            raise ValueError("Keep upstream readings separate")
        receipt = parent/"scores.inputs.json"
        inputs[str(receipt)] = digest(receipt)
        prior = read(receipt)
        if (prior["split"] != args.split or prior["revisions"] != omni_upstream.REVISIONS
                or prior["output"] != digest(parent/"scores.csv")):
            raise ValueError("Stale reference")
        pinned = prior["inputs"]
    families = {k: 30 for k in (*NAME, "distinct_single", "distinct_combined")}
    families.update(increment=12, vs_word_fit=24, vs_advance=24)
    tables = {k: [] for k in families}
    stamp = bench.direct.fingerprint(dict(inputs=inputs, faces=[str(args.font), str(args.alternative)]))
    for model in MODELS:
        files = {}
        raw = bench.inference(opts, cfg, model, cases, files)
        if pinned is not None and any(pinned[k] != v for k, v in files.items()):
            raise ValueError("Prior images or readings changed")
        inputs.update(files)
        checker = repair.Paragraph(args.font, *repair.tokenizers(cfg, model))
        runtime = bench.direct.fingerprint(bench.runtime(opts, cfg, model))
        records = {}
        for i, c in enumerate(cases, 1):
            if inputs[str(c.path)] != digest(c.path):
                raise ValueError("Unexpected image")
            result = args.output/"review"/model/f"{c.index:03d}.json"
            identity = dict(request=c.kind, image=inputs[str(c.path)], settings=stamp, runtime=runtime,
                            source=bench.direct.fingerprint(raw[c.key]))
            records[c.key] = memo(result, identity, lambda: review(c, raw[c.key], checker, registration),
                                  args, inputs)
            if i % 50 == 0:
                print(model, i, "of", len(cases), flush=True)
        target = args.output/(model+".json")
        save(target, records)
        inputs[str(target)] = digest(target)
        for name, row in table_rows(rows, cases, shared, model, raw, records, pairs):
            tables[name].append(row)
    samples, labels = notes.roster(Path(cfg["bench_root"]), args.split, inputs)
    words, letters = [], []
    for model in MODELS:
        records = read(args.output/(model+".json"))
        a, b = positions([r for r, _ in samples], labels, records, model)
        words.extend(a)
        letters.extend(b)
    tables = {k: list(repair.audit.adjusted(v, families[k])) for k, v in tables.items()}
    tables["words"] = list(marked_letter.nearby.adjusted(words, len(CONTRASTS)*len(NAME)*len(MODELS)))
    tables["letters"] = letters
    outputs = {}
    for name, table in tables.items():
        dst = args.output/(name+".csv")
        print(write_table(table, dst), dst)
        outputs[name] = digest(dst)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs, split=args.split, shared=len(shared),
                                         revisions=omni_upstream.REVISIONS, reuse_checked=bool(args.from_checked)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--split", choices=bench.SPLITS, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--from-checked", type=Path, help="Reuse verified GPU outputs")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true", help="Require completed readings and reviews")
    mode.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.output is None:
        args.output = Path("runs/evidence/registered-"+args.split)
    run(args)
