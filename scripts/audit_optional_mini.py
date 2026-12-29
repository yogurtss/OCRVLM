#!/usr/bin/env python3
"""Keep the earlier endpoint fixed and separate subsequent structure and notation choices."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

from PIL import Image

import audit_final_mini as earlier
import read_reviewed_ocr as reader
import read_table_markers as markers
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


PAIRS = (("native", "review"), ("native_format", "review_format"),
         ("native_format", "retain"), ("native", "retain"), ("prior", "review"))
repair = earlier.repair


def source(folder, receipt, split, model, inputs):
    note = folder/receipt
    inputs[str(note)] = digest(note)
    meta = read(note)
    if "revisions" in meta and meta["revisions"] != REVISIONS:
        raise ValueError("Table scoring version changed")
    path = folder/split/(model+".json")
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != meta["inputs"][str(path)]:
        raise ValueError(f"Unverified input {path}")
    return read(path)


def collect(args, split, cases, model, inputs):
    items = source(args.root/"final-audit", "mini.inputs.json", split, model, inputs)
    tables = source(args.root/"table-markers", "inputs.json", split, model, inputs)
    if set(items) != {c.key for c in cases} or set(tables) != {c.key for c in cases if c.kind == "table"}:
        raise ValueError("Changed mini selection")
    prior = earlier.readings(items, earlier.GUARD)
    results = {}
    for case in cases:
        k = case.key
        before = prior[k]
        original, review = before["original"], before["pred"]
        if case.kind == "table":
            with Image.open(case.path) as img:
                after = markers.evaluate(img.convert("RGB"), original, review)["predictions"]["combined"]
            record = tables[k]
            if (original, review, after) != (record["baseline"], record["checked"], record["combined"]):
                raise ValueError("Inconsistent table decision")
            review = after
        variants = reader.present(case.kind, original, review)
        variants["prior"] = items[k]["texts"][earlier.JOINT]
        if set(variants) != set(reader.VARIANTS) | {"prior"}:
            raise ValueError("Missing convention")
        results[k] = dict(texts=variants, pp6=before["pp6"])
    return results


def summarize(data, groups, model, pairs, start, end):
    inputs = {}
    for k, r in data.items():
        x = r["texts"]
        inputs[k] = dict(original=x[start], spaced=x["prior"], pred=x[end], pp6=r["pp6"])
    for z in repair.score(groups, inputs, model, pairs, "combined"):
        # Leave the source-group exchange against the specified start. The prior is descriptive.
        yield {k: v for k, v in z.items() if not k.startswith("vs_checked_") and k != "method"}


def run(args):
    cfg = load_config(args.config)
    pair = upstream_pairs(args.upstream)
    files = (args.config, __file__, earlier.__file__, reader.__file__, reader.notation.__file__,
             markers.__file__, markers.width_check.__file__, repair.__file__)
    inputs = {str(p): digest(p) for p in files}
    output = defaultdict(list)
    for split in ("lock", "dev"):
        rows, cases, overlap = repair.mini(Namespace(split=split), cfg, inputs)
        batches = {name: repair.audit.batches(rows, cases, excluded)
                   for name, excluded in (("scores", set()), ("distinct", overlap))}
        totals = defaultdict(list)
        for model in MODELS:
            data = collect(args, split, cases, model, inputs)
            path = args.output/split/(model+".json")
            save(path, data)
            inputs[str(path)] = digest(path)
            for start, end in PAIRS:
                for stage, groups in batches.items():
                    series = summarize(data, groups, model, pair, start, end)
                    totals[stage, start, end].extend(dict(split=split, reference=start, variant=end, **r) for r in series)
            print(split, model, len(data), flush=True)
        for (stage, _, _), series in totals.items():
            output[stage].extend(repair.audit.adjusted(series, 30))
    saved = {}
    for key, values in output.items():
        path = args.output/(key+".csv")
        print(write_table(values, path), path)
        saved[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=saved, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/optional-mini"))
    run(cli.parse_args())
