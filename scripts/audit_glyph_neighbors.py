#!/usr/bin/env python3
"""Reuse verified native and checked transcripts, read the same pixels and test within-image evidence."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import csv
from math import isclose
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer

import benchmark_checked_mini as bench
from audit_checked_mini import adjusted, batches
import probe_repeated_spelling as swap
import read_glyph_neighbors as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


METHODS = (app.PRIMARY, *app.CONTROLS)


def apply_both(path, native, checked, tok, limit, advance):
    """Compute the same comparison on two pre-existing outputs. Never share labels across them."""
    with Image.open(path) as im:
        image = im.convert("RGB")
    result = {}
    for k, text in zip(app.BASES, (native, checked), strict=True):
        result[k] = app.verify(image, text, tok, limit, advance, controls=True)
    return result


def tokenizers(cfg, model):
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    return tok, cfg["runtime"]["max_new_tokens"]["text"]


def word_totals(samples, data, mode):
    stats = Counter()
    for r in samples:
        item = data[r["sample_id"]]
        detail = item["results"][mode]
        edits = [dict(e, start=e["index"], end=e["index"]+1) for e in detail["edits"]]
        stats.update(target_spelling.count(r["spans"], item["before"], detail["pred"], edits))
    return dict(stats)


def compare(groups, observations, model, split, upstream, records, base):
    index = {(bench.scoring.LOCAL | bench.scoring.DATASETS)[name]: items
             for (name, _), items in groups.items()}
    data = {k: v[base] for k, v in observations.items()}
    for method in METHODS:
        proposals = {
            k: dict(original=v["before"], spaced=v["before"], pred=v["results"][method]["pred"], pp6=0)
            for k, v in data.items()
        }
        for r in bench.summarize(groups, proposals, model, upstream):
            dataset = r["dataset"]
            metric = records[model, dataset, r["task"]]
            field = "baseline" if base == "original" else "score"
            if not isclose(r["baseline"], float(metric[field]), abs_tol=1e-12, rel_tol=0):
                raise ValueError("Unmatched starting score")
            samples = index[dataset]
            arr = [data[q["sample_id"]] for q in samples]
            if len(arr) != r["n"]:
                raise ValueError("Missing paragraphs")
            results = [item["results"][method] for item in arr]
            fields = {k: v for k, v in r.items() if k not in ("spaced", "pp6_forwards")
                      and not k.startswith("vs_spaced_")}
            fields.update(
                split=split, reference=base, method=method, sites=sum(v["sites"] for v in arr),
                proposals=sum(v["proposals"] for v in arr), refused=sum(v["refused"] for v in results),
                edits=sum(len(v["edits"]) for v in results),
                relocated=sum("moved_from" in e for v in results for e in v["edits"]),
            )
            yield fields


def mini(args, cfg, advance, inputs):
    upstream = upstream_pairs(args.upstream_root)
    outputs = dict(scores=[], targets=[])
    for split in ("lock", "dev"):
        source = args.root / ("checked-direct" if split == "lock" else "checked-dev")
        verified = {}
        rows, cases = bench.roster(Path(cfg["bench_root"]), verified, split)
        groups = batches(rows, cases, set(), paragraphs=True)
        if len(groups) != 4:
            raise ValueError("Unexpected set of paragraph tasks")
        paragraphs = [c for c in cases if c.kind == "paragraph"]
        targets = groups["chaos_bench_block", "paragraph"]
        table, receipt = source/"scores.csv", source/"scores.inputs.json"
        metadata = read(receipt)
        inputs[str(table)], inputs[str(receipt)] = digest(table), digest(receipt)
        if (metadata["output"] != inputs[str(table)] or metadata["split"] != split
                or metadata["revisions"] != REVISIONS):
            raise ValueError("Changed scores or different protocol")
        with table.open(encoding="utf8") as f:
            records = {(r["model"], r["dataset"], r["task"]): r for r in csv.DictReader(f)}
        comparisons = []
        for model in MODELS:
            opts = Namespace(device=args.device, output=source, split=split, cached=True)
            old = bench.inference(opts, cfg, model, cases, verified)
            tok, limit = tokenizers(cfg, model)
            results = {c.key: apply_both(c.path, old[c.key]["original"], old[c.key]["pred"],
                                         tok, limit, advance) for c in paragraphs}
            path = args.output/split/(model+".json")
            save(path, results)
            inputs[str(path)] = digest(path)
            for base in app.BASES:
                comparisons.extend(compare(groups, results, model, split, upstream, records, base))
                source_data = {k: item[base] for k, item in results.items()}
                for mode in METHODS:
                    totals = word_totals(targets, source_data, mode)
                    outputs["targets"].append(dict(split=split, model=model, reference=base,
                                                   method=mode, **totals))
        if any(metadata["inputs"][p] != v for p, v in verified.items()):
            raise ValueError("Starting transcripts changed during evaluation")
        inputs.update(verified)
        outputs["scores"].extend(adjusted(comparisons, len(METHODS)*24))
    return outputs


def crossing(args, cfg, advance, inputs):
    scoring = swap.scoring
    opts = Namespace(output=args.root/"repeated-spelling", cached=True, device=args.device)
    receipt = opts.output/"inputs.json"
    meta = read(receipt)
    inputs[str(receipt)] = digest(receipt)
    verified = {}
    samples = swap.roster(Path(cfg["bench_root"]), opts.output, True, verified)
    scores, comparisons = [], []
    for model in MODELS:
        old = swap.infer(opts, cfg, model, samples, verified)
        tok, limit = tokenizers(cfg, model)
        trial, notes = {}, {}
        for s in samples:
            key, record = s["key"], {}
            for case, path in s["paths"].items():
                t = old[key][case]
                info = apply_both(path, t["original"], t["checked"], tok, limit, advance)
                record[case] = {base: detail["before"] for base, detail in info.items()}
                for base in app.BASES:
                    for name in (app.PRIMARY, "elsewhere"):
                        record[case][base+"_"+name] = info[base]["results"][name]["pred"]
                notes[path.stem] = info
            trial[key] = {arm: scoring.indicators(s, {k: v[arm] for k, v in record.items()})
                          for arm in record["XO"]}
        if len(notes) != 120 or len(trial) != 30:
            raise ValueError("Incomplete crossed comparison")
        storage = args.output/"crossed"/(model+".json")
        save(storage, notes)
        inputs[str(storage)] = digest(storage)
        for arm in trial[samples[0]["key"]]:
            total = Counter()
            for item in trial.values():
                total.update(item[arm])
            scores.append(dict(model=model, reader=arm, **total))
        for base in app.BASES:
            method = base+"_"+app.PRIMARY
            for ref in (base, base+"_elsewhere"):
                for metric in scoring.ENDPOINTS:
                    paired = [s[method][metric]-s[ref][metric] for s in trial.values()]
                    comparisons.append(dict(model=model, reference=ref, method=method, metric=metric,
                                            n=len(paired), wins=paired.count(1), losses=paired.count(-1),
                                            net=sum(paired), exact=exchange(paired)))
    if any(meta["inputs"][k] != v for k, v in verified.items()):
        raise ValueError("Changed crossed comparison input")
    inputs.update(verified)
    return dict(crossed=scores, tests=list(adjusted(comparisons, 24)))


def run(args):
    cfg = load_config(args.config)
    advance = app.glyphs.Advances(args.font)
    paths = (args.config, args.font, __file__, app.__file__, app.glyphs.__file__, target_spelling.__file__,
             bench.__file__, swap.__file__, swap.scoring.__file__)
    inputs = {str(p): digest(p) for p in paths}
    output = crossing(args, cfg, advance, inputs) if args.crossed else mini(args, cfg, advance, inputs)
    tables = {}
    for name, rows in output.items():
        path = args.output/(name+".csv")
        print(write_table(rows, path), path)
        tables[name] = digest(path)
    name = "crossed.inputs.json" if args.crossed else "mini.inputs.json"
    save(args.output/name, dict(inputs=inputs, outputs=tables, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0", help="Device recorded for the existing generation")
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/glyph-neighbors"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--crossed", action="store_true")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    run(cli.parse_args())
