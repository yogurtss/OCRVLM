#!/usr/bin/env python3
"""Hold both frozen starting texts fixed and change just the color input to letter review."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import audit_paragraph_font as fonts
import benchmark_ocr_repair as repair
from audit_checked_mini import adjusted
from audit_matched_letters import BASES, checked_input
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import ink_channels as ink, target_spelling
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


def roster(args, cfg, check):
    root = Path(cfg["bench_root"])
    plan = read(check(args.root/"checked"/"plan.json"))
    rows, paths = {}, {}
    for name, ids in plan["panels"].items():
        for row in manifests(args.root, root, name, check):
            path = check(root/row["image"])
            key = ids[row["sample_id"]]
            if digest(path) != key:
                raise ValueError("Image hash does not match plan")
            prior = rows.setdefault(key, dict(row, sample_id=key))
            # Only the targeted spelling comparison uses page groups. Ordinary duplicates
            # can be represented by page in the mini and by document in its archive.
            fields = ["source", "gt", "spans"]
            if row["source"] == "chaos_bench_block":
                fields.append("group_id")
            if any(prior.get(k) != row.get(k) for k in fields):
                raise ValueError("Image references disagree")
            paths[key] = path
    if len(rows) != 876 or sum(r["source"] == "chaos_bench_block" for r in rows.values()) != 311:
        raise ValueError("Incomplete history")
    return rows, paths


def pixel_summary(rows, paths):
    groups = {"targets": [], "ordinary": []}
    for key, path in paths.items():
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        group = "targets" if rows[key]["source"] == "chaos_bench_block" else "ordinary"
        groups[group].append((ink.orientation(rgb), np.ptp(rgb, axis=2).max()))
    for name, values in groups.items():
        signs, diff = np.asarray(values).T
        yield dict(group=name, n=len(values), gray=int(sum(diff == 0)), positive=int(sum(signs > 0)),
                   above_quarter=int(sum(signs > .25)), negative=int(sum(signs < -.25)),
                   median=float(np.median(signs)), minimum=float(signs.min()), maximum=float(signs.max()))


def review(rgb, raw, engine):
    values = {base: dict(before=raw[base]["source"], results={}) for base in BASES}
    for name in ink.VIEWS:
        altered = ink.transform(rgb, name)
        if not np.array_equal(altered.sum(2), rgb.sum(2)):
            raise ValueError("Channel intervention altered mean brightness")
        image = Image.fromarray(altered)
        results = {text: engine.review(image, text)
                   for text in dict.fromkeys(x["before"] for x in values.values())}
        for base, info in values.items():
            result = results[info["before"]]
            if name == "rgb":
                prior = fonts.app.result(raw[base]["observations"], "fixed")
                if any(result[k] != prior[k] for k in ("source", "shaped", "templated", "pred")):
                    raise ValueError("Did not reproduce earlier word fit")
            info["results"][name] = fonts.combine(result)
    return values


def compare(rows, data, base, name):
    changes = Counter()
    for key, r in rows.items():
        if r["source"] == "chaos_bench_block":
            pred = data[key][base]["results"]
            def count(view):
                text = pred[view]["pred"]
                return sum(bool(target_spelling.occurrences(text, s["visible"]))
                           for s in r["spans"] if s["visible"] != s["prior"])
            changes[r["group_id"]] += count("rgb") - count(name)
    values = list(changes.values())
    return dict(pages=len(values), rgb_better=sum(x > 0 for x in values),
                rgb_worse=sum(x < 0 for x in values), net=sum(values),
                min_without_page=sum(values)-max(values), exact=exchange(values))


def run(args):
    files = (args.config, __file__, ink.__file__, fonts.__file__, fonts.previous.__file__,
             target_spelling.__file__, repair.__file__, repair.app.__file__, repair.app.rules.__file__,
             repair.app.letters.__file__, repair.app.letters.shape.__file__, fonts.matched.__file__,
             repair.app.letters.rules.__file__, repair.app.rules.glyphs.__file__)
    inputs = {str(p): digest(p) for p in files}
    cfg = load_config(args.config)
    prior = args.root/"paragraph-fonts"
    check = checked_input(prior/"history.inputs.json", inputs)
    for f in (args.font, args.config, repair.__file__, repair.app.rules.__file__,
              repair.app.letters.rules.__file__, repair.app.rules.glyphs.__file__):
        check(Path(f))
    rows, paths = roster(args, cfg, check)
    sources = {model: check(prior/"history"/(model+".json")) for model in MODELS}
    if args.plan:
        print(len(rows), "images,", len(sources), "models,", len(ink.VIEWS), "views")
        return
    receipt = args.output/"inputs.json"
    previous = read(receipt) if args.cached else {}
    summary, tests = [], []
    for model, source in sources.items():
        raw = read(source)
        dest = args.output/(model+".json")
        if args.cached:
            if digest(dest) != previous["inputs"][str(dest)]:
                raise ValueError("Changed pixel checks")
            data = read(dest)
        else:
            engine = repair.Paragraph(args.font, *fonts.peers.tokenizers(cfg, model))
            data = {}
            for i, (key, path) in enumerate(paths.items(), 1):
                with Image.open(path) as image:
                    data[key] = review(np.asarray(image.convert("RGB")), raw[key], engine)
                if i % 100 == 0 or i == len(rows):
                    print(model, i, len(rows), flush=True)
            save(dest, data)
        inputs[str(dest)] = digest(dest)
        if not data.keys() == rows.keys() == raw.keys():
            raise ValueError("Missing paired observations")
        for base in BASES:
            totals = {}
            for name in ink.VIEWS:
                keys = dict(model=model, reference=base, method=name)
                entry = fonts.previous.archive(rows, data, rows.keys(), base, name)
                summary.append(dict(**keys, **entry))
                totals[name] = entry["whole"]
                if name != "rgb":
                    effect = compare(rows, data, base, name)
                    if effect["net"] != totals["rgb"]-totals[name]:
                        raise ValueError("Inconsistent grouping")
                    tests.append(dict(**keys, **effect))
    tables = dict(pixels=list(pixel_summary(rows, paths)), history=summary, tests=list(adjusted(tests, 18)))
    outputs = {}
    for key, items in tables.items():
        path = args.output/(key+".csv")
        print(write_table(items, path), path)
        outputs[key] = digest(path)
    info = dict(inputs=inputs, outputs=outputs)
    if args.cached and info != previous:
        raise ValueError("Cached reading does not reproduce previous result")
    if not args.cached:
        save(receipt, info)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/ink-channels"))
    cli.add_argument("--cached", action="store_true")
    cli.add_argument("--plan", action="store_true")
    run(cli.parse_args())
