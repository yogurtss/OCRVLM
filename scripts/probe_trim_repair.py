#!/usr/bin/env python3
"""Carry punctuation-insensitive word checks back to the existing paragraph, preserving its text."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
import probe_distributed as previous
from probe_spaced_blocks import commit, memo
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import block_check, paragraph_rows, spelling_priority, word_consensus
from ocr_mech.metrics import target_spelling
from ocr_mech.metrics.behavior import distance
from ocr_mech.report.evidence_tables import MODELS, write_table


STRICT, TRIMMED = previous.TWO


def transfer(ctx, raw, strict, trimmed, edits, limit):
    """Only relocate an exact old word, with matching neighboring characters on the parent."""
    unchanged = dict(pred=strict, changes=[])
    if trimmed == strict:
        return unchanged
    active = [e for e in edits if trimmed[e["start"]:e["end"]] == e["new"]]
    if word_consensus.revise(raw, active) != trimmed:
        return unchanged
    matches = word_consensus.index(strict)
    repairs = []
    for e in active:
        neighbors = word_consensus.context(raw, e["start"], e["end"])
        m = word_consensus.locate(neighbors, matches, e["new"])
        if m is None or m[0] != e["old"]:
            continue
        repairs.append(dict(e, start=m.start(), end=m.end()))
    counts = Counter(e["start"] for e in repairs)
    accepted = [e for e in repairs if counts[e["start"]] == 1]
    changed = commit(ctx, strict, accepted, limit) if accepted else None
    return dict(pred=changed, changes=accepted) if changed is not None else unchanged


@torch.inference_mode()
def transcribe(reader, path):
    """Share PP6 and the two word views between strict and punctuation-insensitive checks."""
    if reader.method != block_check.METHOD or reader.scope != "paragraph":
        raise ValueError("Expected revised paragraph reader")
    decoder = reader.decoder
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    cache = {}
    for step in reader.steps:
        cache[step] = decoder.predict(path, meta, step, cache)
    base, extent, printed = (cache[k] for k in ("baseline", "document_extent", "printed_agreement"))
    with Image.open(path) as fp:
        im = fp.convert("RGB")
    rows = paragraph_rows.observe(
        decoder.adapter, decoder.decode, im, base, reader.limit,
        scale=reader.zoom["scale"], area=reader.zoom["area"],
    )
    empty = dict(records=[{} for _ in printed["edits"]], variants=dict(
        gap=dict(pred=base["pred"], accepted=0, rejected_budget=0)
    ))
    choices, route = block_check.choose(
        im, base, cache["document_evidence"], extent, cache["paragraph_coverage"], printed,
        rows, empty,
    )
    parent = spelling_priority.decide(choices, route, extent["reason"])
    old = choices["block_check"]
    strict = trimmed = old
    reads = 0
    if previous.needed(parent):
        pair = previous.inspect(decoder.context, im, printed, parent, reader.limit,
                                methods=previous.TWO)
        strict, trimmed = (pair["decisions"][k]["pred"] for k in previous.TWO)
        reads = sum(map(len, pair["records"]))
    raw = base["pred"]
    value = transfer(decoder.context, raw, strict, trimmed, printed["edits"], reader.limit)
    return dict(original=raw, strict=strict, trimmed=trimmed, checks=reads, **value)


def summarize(model, cohort, rows, data, direct):
    records = []
    totals = Counter(changed=0, new_words=0, changed_length=0, more_than_one=0,
                     trimmed_edits=0, carried_edits=0, skipped=0)
    for row in rows:
        entry = data[row["sample_id"]]
        a, b = (entry["texts"][name] for name in previous.TWO)
        output = dict(pred=a, changes=[])
        if a != b:
            output = direct[entry["stamp"]]
            n = distance(a, b)
            delta = distance(a, output["pred"])
            if (output["strict"], output["trimmed"], output["original"], output["checks"]) != (
                a, b, entry["texts"]["baseline"], entry["costs"][STRICT]
            ):
                raise ValueError("Direct method check failed")
            if (delta != len(output["changes"]) or len(output["pred"]) != len(a)
                    or word_consensus.revise(a, output["changes"]) != output["pred"]):
                raise ValueError("Nonlocal output in word relocation")
            totals.update(changed=1, new_words=int(delta > 0), changed_length=int(len(a) != len(b)),
                          more_than_one=int(n > 1), trimmed_edits=n, carried_edits=delta,
                          skipped=int(not delta))
        counts = target_spelling.count(row["spans"], a, output["pred"], output["changes"])
        records.append(dict(counts, strict=sum(s["visible"] in a for s in row["spans"]),
                            trimmed=sum(s["visible"] in b for s in row["spans"])))
    tally = sum((Counter(v) for v in records), Counter())
    return dict(model=model, cohort=cohort, n=len(rows), **totals, **{
        k: tally[k] for k in ("labels", "strict", "trimmed", "official", "whole", "gained",
                             "lost", "position", "iou_half", "outside")
    })


def audit(args, cfg):
    root = args.root / "distributed"
    file = root / "inputs.json"
    receipt = read(file)
    if receipt["driver"] != digest(previous.__file__) or receipt["device"] != args.device:
        raise ValueError("Changed distributed reading protocol")
    inputs = {str(k): digest(k) for k in (file, __file__, previous.__file__)}

    def checked(path):
        inputs[str(path)] = digest(path)
        if receipt["inputs"][str(path)] != inputs[str(path)]:
            raise ValueError(f"Input changed at {path}")
        return path

    checked(args.config)
    bench = Path(cfg["bench_root"])
    panels = {k: manifests(args.root, bench, k, checked) for k in previous.prior.COHORTS}
    results = []
    for model in MODELS:
        version = fingerprint(dict(model=protocol(cfg, model, args.device), code=digest(__file__)))
        changes, original, sets = {}, {}, {}
        for g, rows in panels.items():
            data = read(checked(root / model / (g + ".json")))
            if len(rows) != len(data) or {r["sample_id"] for r in rows} != data.keys():
                raise ValueError("Missing paragraph")
            sets[g] = data
            for r in rows:
                item = data[r["sample_id"]]
                path = checked(bench / r["image"])
                stamp = inputs[str(path)]
                if item["stamp"] != stamp or original.setdefault(stamp, item) != item:
                    raise ValueError("Mismatched image")
                if item["texts"][STRICT] != item["texts"][TRIMMED]:
                    if r["source"] != "chaos_bench_block":
                        raise ValueError("Additional differences require complete text scoring")
                    changes[stamp] = path
        if len(original) != 876:
            raise ValueError("Incomplete panel collection")
        print(model, len(original), "unique,", len(changes), "direct rechecks", flush=True)
        if args.plan:
            continue
        direct = {}
        reader = None

        def generate():
            nonlocal reader
            if reader is None:
                reader = FrozenReader(deepcopy(cfg), model, "paragraph", "revised", args.device)
            return transcribe(reader, image)

        for stamp, image in changes.items():
            dest = args.output / model / (stamp + ".json")
            identity = dict(image=stamp, settings=version)
            direct[stamp] = memo(dest, identity, generate, args, inputs)
        del reader
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        for g in ("mini", "archive", "sibling_blocks"):
            subset = [r for r in panels[g] if r["source"] == "chaos_bench_block"]
            results.append(summarize(model, g, subset, sets[g], direct))
    if not args.plan:
        dest = args.output / "scores.csv"
        write_table(results, dest)
        save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/trim-check"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--image", type=Path)
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if not args.model:
            cli.error("--image requires a model")
        engine = FrozenReader(cfg, args.model, "paragraph", "revised", args.device)
        print(json.dumps(transcribe(engine, args.image), ensure_ascii=False))
    elif args.model:
        cli.error("Supply a paragraph with --image")
    else:
        audit(args, cfg)
