#!/usr/bin/env python3
"""Measure the native read, one-generation letter check and combined repair on the same mini."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from PIL import Image
import torch

import audit_checked_mini as audit
from audit_glyph_neighbors import tokenizers
import benchmark_checked_mini as bench
import read_ocr_repair as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


BASES = {"single": "original", "combined": "pred"}


class Paragraph:
    """Replay both pixel checks on one starting transcription without reloading the VLM."""

    def __init__(self, font, tokenizer, limit):
        self.tok, self.limit = tokenizer, limit
        self.templates = app.letters.rules.Templates(font)
        self.engine = app.rules.WordFit(font)

    def review(self, image, source):
        bank = self.templates
        shape = app.letters.shape.check(image, source, self.tok, self.limit, bank.advances, bank.geometry)
        options = app.letters.review(image, source, shape, self.tok, self.limit, bank, controls=True)
        notes, decisions = app.decide(image, source, shape["pred"], options, self.tok, self.limit, self.engine)
        chosen = decisions[app.rules.MAIN]
        return dict(source=source, shaped=shape["pred"], templated=options["templates"]["pred"],
                    geometry_edits=shape["edits"], word_proposals=notes, **chosen)


def review(path, kind, sample, checker):
    original, checked = sample["original"], sample["pred"]
    if kind != "paragraph":
        return dict(single=dict(source=original, pred=original), combined=dict(source=checked, pred=checked))
    with Image.open(path) as image:
        # Identical inputs necessarily give identical checks. No edits flow between the two arms.
        results = {text: checker.review(image, text) for text in dict.fromkeys((original, checked))}
    return dict(single=results[original], combined=results[checked])


def predictions(raw, records, mode):
    if records.keys() != raw.keys() or mode not in BASES:
        raise ValueError("Missing or unexpected observations")
    data = {}
    for k, fields in raw.items():
        rec = records[k][mode]
        if fields[BASES[mode]] != rec["source"]:
            raise ValueError("Mismatched source transcript")
        data[k] = dict(original=fields["original"], spaced=fields["pred"], pred=rec["pred"],
                       pp6=0 if mode == "single" else fields["pp6"])
    return data


def score(groups, data, model, upstream, mode):
    for row in bench.summarize(groups, data, model, upstream):
        if mode == "single":
            row["method"] = app.SINGLE if row["scope"] == "paragraph" else "baseline"
        elif row["scope"] == "paragraph":
            row["method"] = app.COMBINED
        yield {k.replace("spaced", "checked"): v for k, v in row.items()}


def compare(rows, cases, shared, model, data, pairs, mode):
    for key, exclude in [("", set()), ("distinct_", shared)]:
        groups = audit.batches(rows, cases, exclude)
        yield key+mode, list(score(groups, data, model, pairs, mode))
    if mode == "combined":
        text = audit.batches(rows, cases, set(), paragraphs=True)
        changes = []
        ref = {k: dict(v, original=v["spaced"]) for k, v in data.items()}
        for r in score(text, ref, model, pairs, mode):
            if r["delta"] != r["vs_checked_delta"]:
                raise ValueError("Wrong reference in incremental comparison")
            r.pop("baseline")
            changes.append({k: v for k, v in r.items() if not k.startswith("vs_checked_")})
        yield "increment", changes


def mini(args, cfg, inputs):
    root = Path(cfg["bench_root"])
    rows, cases = bench.roster(root, inputs, args.split)
    other = "dev" if args.split == "lock" else "lock"
    manifest = root/f"mini_suite/mini_paddle_{other}.jsonl"
    if digest(manifest) != read(bench.direct.LOCK)["inputs"][str(manifest.relative_to(root))]:
        raise ValueError("Changed manifest for excluding shared sources")
    inputs[str(manifest)] = digest(manifest)
    shared = audit.overlap(rows, bench.direct.read_rows(manifest))
    distinct = audit.batches(rows, cases, shared)
    kept = sum(map(len, distinct.values()))
    if len(shared) != 3 or kept != {"lock": 353, "dev": 367}[args.split]:
        raise ValueError("Unexpected shared documents")
    print(args.split, len(cases), "cases,", kept, "after dropping overlapping documents", flush=True)
    return rows, cases, shared


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = [__file__, args.config, args.font, app.__file__, app.rules.__file__, app.letters.__file__,
             app.letters.rules.__file__, app.letters.shape.__file__, app.match.__file__,
             app.match.prior.__file__, app.match.glyphs.__file__, app.letters.shape.geometry.__file__,
             bench.__file__, audit.__file__]
    inputs = {str(p): digest(p) for p in files}
    rows, cases, shared = mini(args, cfg, inputs)
    pairs = upstream_pairs(args.upstream_root)
    source = args.from_checked or args.output/"readings"
    opts = Namespace(output=source, split=args.split, device=args.device,
                     cached=bool(args.from_checked or args.cached))
    if args.plan:
        app.rules.WordFit(args.font)
        for model in MODELS:
            print(model, bench.direct.fingerprint(bench.runtime(opts, cfg, model)))
        return
    if args.from_checked and args.from_checked.resolve() == args.output.resolve():
        raise ValueError("Keep earlier results separate")
    pinned = None
    if args.from_checked:
        manifest = source/"scores.inputs.json"
        receipt = read(manifest)
        inputs[str(manifest)] = digest(manifest)
        if (receipt["split"] != args.split or receipt["revisions"] != REVISIONS or
                receipt["output"] != digest(source/"scores.csv")):
            raise ValueError("Earlier scores, revision or split changed")
        pinned = receipt["inputs"]
    if not opts.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    tables = {k: [] for k in ("single", "combined", "increment", "distinct_single", "distinct_combined")}
    for model in MODELS:
        sources = {}
        raw = bench.inference(opts, cfg, model, cases, sources)
        if pinned is not None and any(pinned[k] != v for k, v in sources.items()):
            raise ValueError("Changed prior predictions")
        inputs.update(sources)
        check = Paragraph(args.font, *tokenizers(cfg, model))
        result = {}
        for c in cases:
            if inputs[str(c.path)] != digest(c.path):
                raise ValueError("Changed input image")
            result[c.key] = review(c.path, c.kind, raw[c.key], check)
        path = args.output/(model+".json")
        save(path, result)
        inputs[str(path)] = digest(path)
        for mode in BASES:
            data = predictions(raw, result, mode)
            for name, values in compare(rows, cases, shared, model, data, pairs, mode):
                tables[name].extend(values)
        print(model, len(result), "paired observations", flush=True)
    outputs = {}
    for name, results in tables.items():
        n = 12 if name == "increment" else 30
        path = args.output/(name+".csv")
        print(write_table(list(audit.adjusted(results, n)), path), path)
        outputs[name] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs, split=args.split,
                                         revisions=REVISIONS, shared=len(shared),
                                         reuse_checked=args.from_checked is not None))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--split", choices=bench.SPLITS, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--from-checked", type=Path, help="Reuse a complete benchmark_checked_mini run")
    mode.add_argument("--cached", action="store_true", help="Rescore this run's own GPU reads")
    mode.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.output is None:
        args.output = Path("runs/evidence/repair-"+args.split)
    run(args)
