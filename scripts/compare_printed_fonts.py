#!/usr/bin/env python3
"""Does a font selected on one paragraph transfer when the actual font is absent from the bank?"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

from audit_checked_mini import adjusted
from audit_glyph_neighbors import tokenizers
import probe_printed_pairs as trial
import read_paragraph_font as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import printed_pairs as scoring
from ocr_mech.report.evidence_tables import MODELS, write_table


METHODS = ("fixed", "pooled", "stable", "masked")


def sources(args, inputs):
    inputs.update({str(args.fonts/f): digest(args.fonts/f) for f in app.rules.FACES})
    for path in (__file__, app.__file__, app.rules.__file__, trial.__file__, scoring.__file__,
                 app.app.__file__, app.app.rules.__file__, app.app.letters.__file__,
                 app.app.letters.rules.__file__, app.app.rules.glyphs.__file__,
                 Path(__file__).with_name("benchmark_ocr_repair.py")):
        inputs[str(path)] = digest(path)


def load_observations(args, inputs):
    note = args.root/("fixed.inputs.json" if args.fixed else "inputs.json")
    receipt = read(note)
    inputs[str(note)] = digest(note)
    for p, recorded in receipt["inputs"].items():
        current = digest(p)
        if recorded != current or inputs.setdefault(p, current) != current:
            raise ValueError("Changed input or transcription")
    for k, recorded in receipt["outputs"].items():
        if digest(args.root/(k+".csv")) != recorded:
            raise ValueError("Prior summary changed")
    samples = read(args.root/"design.json")
    if len(samples) != 240 or len({s["id"] for s in samples}) != 240:
        raise ValueError("Missing or duplicate pairs")
    return samples


def evaluate(args, samples, engine, name, inputs):
    dest = args.output/(name+".json")
    prior = args.root/"fixed"/name/app.rules.REFERENCE if args.fixed else args.root/name
    records = read(dest) if args.cached else {}
    for i, s in enumerate(samples):
        if not args.cached:
            records[s["id"]] = {}
        for form, file in s["paths"].items():
            src = prior/(Path(file).stem+".json")
            row = read(src)["result"]
            if digest(src) != inputs[str(src)] or inputs[file] != digest(file):
                raise ValueError("Changed image or observation")
            if not args.cached:
                with Image.open(file) as im:
                    records[s["id"]][form] = engine.review(im, row["raw"], controls=True)
            check = records[s["id"]][form]
            fixed = app.result(check, "fixed")
            if (fixed["source"], fixed["shaped"], fixed["templated"], fixed["pred"]) != tuple(
                row[k] for k in scoring.TASKS
            ):
                raise ValueError("Fixed-font check failed to reproduce the prior endpoints")
        if (i+1) % 60 == 0:
            print(name, i+1, len(samples), flush=True)
    if not args.cached:
        save(dest, records)
    inputs[str(dest)] = digest(dest)
    return records


def summarize(samples, observations, name):
    if len(samples) != len(observations) or {s["id"] for s in samples} != observations.keys():
        raise ValueError("Unexpected set of observations")
    panels, counts, tests = {}, [], []
    for s in samples:
        items = observations[s["id"]]
        panel = {}
        for setting in METHODS:
            texts = {k: app.result(v, setting)["pred"] for k, v in items.items()}
            t = scoring.indicators(s["record"], texts)
            choices = [items[k]["choices"][setting] for k in scoring.FORMS]
            t.update(chosen=sum(c == s["face"] for c in choices),
                     changed_face=choices[0] != choices[1],
                     use_reference=choices.count(app.rules.REFERENCE))
            panel[setting] = t
        panels[s["id"]] = panel
    faces = sorted({s["face"] for s in samples})
    for font in ["all", "other", *faces]:
        for size in ["all", *scoring.RENDER]:
            pairs = [(s["page"], panels[s["id"]]) for s in samples
                     if (font == "all" or s["face"] == font or (font == "other" and s["face"] != scoring.REFERENCE))
                     and size in ("all", s["render"])]
            if not pairs:
                raise ValueError("Incomplete font or rendering panel")
            meta = dict(model=name, font=font, render=size)
            for method in METHODS:
                t = Counter()
                for _, data in pairs:
                    t.update(data[method])
                counts.append(dict(**meta, method=method, **t, cer=t["edits"]/t["chars"]))
            if font in ("all", "other") and size == "all":
                trial_rows = [(i, dict(raw=u["fixed"], word_fit=u["stable"])) for i, u in pairs]
                for metric in ("track", "normal"):
                    tests.append(dict(**meta, **scoring.group_effect(trial_rows, metric)))
    return counts, tests


def run(args):
    inputs = {str(args.config): digest(args.config)}
    cfg = load_config(args.config)
    sources(args, inputs)
    samples = load_observations(args, inputs)
    scores, tests = [], []
    mode = "fixed" if args.fixed else "live"
    for name in scoring.FORMS if args.fixed else MODELS:
        tok, limit = (trial.Characters(), 512) if args.fixed else tokenizers(cfg, name)
        engine = app.FontCheck(args.fonts, tok, limit)
        if args.plan:
            print(name, list(engine.banks), len(samples))
            continue
        data = evaluate(args, samples, engine, name, inputs)
        rows, stats = summarize(samples, data, name)
        scores.extend(rows)
        tests.extend(stats)
    if args.plan:
        return
    tables = {mode: scores}
    if not args.fixed:
        tables["tests"] = list(adjusted(tests, 12))
    outputs = {}
    for key, table in tables.items():
        file = args.output/(key+".csv")
        print(write_table(table, file), file)
        outputs[key] = digest(file)
    note = args.output/(mode+".inputs.json")
    receipt = dict(inputs=inputs, outputs=outputs)
    if args.cached:
        if read(note) != receipt:
            raise ValueError("Stored comparisons do not reproduce the prior receipt")
    else:
        save(note, receipt)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs/evidence/printed-pairs"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/printed-fonts"))
    p.add_argument("--fixed", action="store_true", help="Only the paired, externally supplied text inputs")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    run(p.parse_args())
