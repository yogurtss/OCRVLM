#!/usr/bin/env python3
"""Use the earlier neighboring-word notes to score complete words and individual letters."""

from argparse import ArgumentParser
from pathlib import Path

import audit_spelling_neighbors as known
import audit_matched_letters as matches
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import marked_letter as slots
from ocr_mech.report.evidence_tables import MODELS, write_table


CONDITIONS = (*known.ARMS, "shape_single", "templates_single", "shape_checked", "templates_checked")
TESTS = [
    ("original", "shape_single"), ("original", "templates_single"),
    ("shape_single", "templates_single"), ("checked", "shape_checked"),
    ("checked", "templates_checked"), ("shape_checked", "templates_checked"),
    ("original", "templates_checked"), ("pp6_votes", "templates_checked"),
    ("templates_single", "templates_checked"),
]
PAIRS = [(m, m) for m in CONDITIONS]+TESTS


def merged(data, records):
    if not data.keys() <= records.keys():
        raise ValueError("Missing earlier predictions")
    result = {}
    for key, row in data.items():
        items = dict(row)
        for src, flag in (("original", "single"), ("checked", "checked")):
            info = records[key][src]
            if info["source"] != row[src]:
                raise ValueError("Different starting transcription")
            items["shape_"+flag] = info["before"]
            items["templates_"+flag] = info["results"]["templates"]["pred"]
        result[key] = items
    return result


def run(args):
    cfg = load_config(args.config)
    files = [args.config, __file__, slots.__file__, slots.nearby.__file__, known.__file__]
    inputs = {str(p): digest(p) for p in files}
    scores, letters = [], []
    for split in known.bench.SPLITS:
        samples, notes = known.roster(Path(cfg["bench_root"]), split, inputs)
        rows = [row for row, _ in samples]
        for r in rows:
            for span in r["spans"]:
                if span["visible"] != span["prior"]:
                    slots.pattern(span)
        if args.plan:
            continue
        old = args.root/"letter-templates"
        verified = matches.checked_input(old/"mini.inputs.json", inputs)
        current = []
        for model in MODELS:
            data = known.predictions(args.root, samples, split, model, inputs)
            rec = read(verified(old/split/(model+".json")))
            values = merged(data, rec)
            pairs = slots.nearby.evaluate(rows, notes, values, PAIRS)
            current.extend(dict(split=split, model=model, **t) for t in pairs)
            labels = slots.summarize(rows, notes, values, CONDITIONS)
            letters.extend(dict(split=split, model=model, **t) for t in labels)
        scores.extend(slots.nearby.adjusted(current, 3*len(TESTS)))
    if not args.plan:
        outputs = {}
        for name, table in [("words", scores), ("letters", letters)]:
            path = args.output/(name+".csv")
            print(write_table(table, path), path)
            outputs[name] = digest(path)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--plan", action="store_true")
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/marked-letter"))
    run(p.parse_args())
