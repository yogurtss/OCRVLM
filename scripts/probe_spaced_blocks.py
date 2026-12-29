#!/usr/bin/env python3
"""Test a second, distributed gap only when a single gap did not support the suggested word."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import copy, deepcopy
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
import probe_spelling_priority as previous
import probe_word_agreement as agreement
import probe_word_scale as scale
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import (
    block_check, paragraph_rows, printed_agreement, spelling_priority, word_literal, word_support,
)
from ocr_mech.interventions.word_consensus import revise
from ocr_mech.interventions.word_views import compact, word_views
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


VIEWS = ("spaced", "padded", "frame")
PRIMARY = "spaced_check"
COHORTS = (*previous.FOLDERS, previous.EXTRA)


def supported(record, proposal):
    return (not record["truncated"] and "�" not in record["pred"]
            and compact(record["pred"]) == proposal)


@torch.inference_mode()
def transcribe_word(ctx, reader, image):
    raw = next(ctx.greedy(ctx.prepare([image], "text"), limit=48))
    base = compact(raw["pred"])
    aux = compact(reader.read(image)[0])
    if not word_support.proposed(raw, aux):
        return dict(pred=base, extra_reads=0)
    first = word_literal.decide(raw, aux, word_literal.read_gap(ctx, image))
    if first != base:
        return dict(pred=first, extra_reads=0)
    view = word_views(image)[0]["spaced"]
    check = next(ctx.greedy(ctx.prepare([view], "text"), limit=48))
    return dict(pred=word_literal.decide(raw, aux, check), extra_reads=1)


def eligible(record):
    """Keep the primary whole-block decisions. No new word is proposed here."""
    choices = record["choices"]
    return (record["route"] in {"gap", "original"} or record["movable"]) and (
        choices["printed_agreement"] != choices["spelling_gap"]
    )


def commit(ctx, text, edits, limit):
    candidate = revise(text, edits)
    ids = ctx.encode(candidate)
    if ids and len(ids) < limit and ctx.tok.decode(ids, skip_special_tokens=True) == candidate:
        return candidate
    return None


def decide(ctx, parent, printed, checks, extras, limit, views):
    """Add a subset of the old PP6 proposals to the original text, never to a rewritten string."""
    choices = parent["choices"]
    raw = choices["baseline"]
    edits = block_check.checked_edits(dict(pred=raw, at_limit=False), printed)
    orig = checks["variants"]["gap"]
    if (printed["pred"] != choices["printed_agreement"] or orig["pred"] != choices["spelling_gap"]
            or len(checks["records"]) != len(edits)):
        raise ValueError("First pass did not reproduce the old decisions")
    keep, pending = [], {}
    for i, (e, r) in enumerate(zip(edits, checks["records"], strict=True)):
        if r.get("skipped") == "tiny":
            continue
        if r["reads"]["gap"] == e["new"]:
            keep.append(e)
        else:
            pending[str(i)] = e
    if (pending.keys() != extras.keys() or any(set(o) != set(views) for o in extras.values())):
        raise ValueError("Missing or unexpected additional views")
    if not orig["rejected_budget"] and revise(raw, keep) != orig["pred"]:
        raise ValueError("Initial word support differs from the transcript")
    proposals, counts = {}, dict(extra_reads=len(pending), proposed=len(edits))
    for v in views:
        additional = [e for k, e in pending.items() if supported(extras[k][v], e["new"])]
        text = commit(ctx, raw, keep + additional, limit) if additional else None
        counts[v + "_added"] = len(additional) if text is not None else 0
        counts[v + "_rejected"] = int(bool(additional) and text is None)
        proposals[v] = text
    return dict(proposals=proposals, counts=counts, extras=extras)


@torch.inference_mode()
def observe(ctx, image, parent, printed, checks, limit, *, controls):
    if not eligible(parent):
        raise ValueError("No unresolved proposal")
    views = VIEWS if controls else VIEWS[:1]
    extras = {}
    for i, (edit, rec) in enumerate(zip(printed["edits"], checks["records"], strict=True)):
        if rec.get("skipped") == "tiny" or rec["reads"]["gap"] == edit["new"]:
            continue
        crop = image.crop(tuple(edit["box"]))
        panels = word_views(crop)[0]
        extra = {v: scale.capture(ctx, panels[v])[0] for v in views if v != "frame"}
        if "frame" in views:
            extra["frame"] = scale.capture(ctx, scale.frame(crop, scale.step_size(ctx)), [6, 32])[0]
        extras[str(i)] = extra
    return decide(ctx, parent, printed, checks, extras, limit, views)


def combine(parent, result, *, controls=True):
    choices = parent["choices"]
    if (result is not None) != eligible(parent):
        raise ValueError("Incorrect additional reading gate")
    views = VIEWS if controls else VIEWS[:1]
    proposals = result["proposals"] if result is not None else dict.fromkeys(views)
    if set(proposals) != set(views):
        raise ValueError("Unexpected set of word views")
    data = {k: choices[k] for k in ("baseline", "review", "block_check", "local_first",
                                    "printed_first", "block_major")}
    for name in views:
        data[name + "_check"] = proposals[name] or choices["local_first"]
    data["spaced_major"] = proposals["spaced"] or choices["block_major"]
    counts = dict(challenged=int(result is not None), extra_reads=0, proposed=0)
    for name in views:
        counts[name + "_added"] = counts[name + "_rejected"] = 0
    if result is not None:
        counts.update(result["counts"])
    return dict(texts=data, counts=counts)


@torch.inference_mode()
def transcribe_block(reader, path):
    """No boxes, dataset ID, stored text or reference enter this path."""
    if reader.method != block_check.METHOD or reader.scope != "paragraph":
        raise ValueError("Expected the revised paragraph reader")
    decoder = reader.decoder
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    cache = {}
    for step in reader.steps:
        cache[step] = decoder.predict(path, meta, step, cache)
    with Image.open(path) as f:
        im = f.convert("RGB")
    base, printed, extent = (cache[k] for k in ("baseline", "printed_agreement", "document_extent"))
    rows = paragraph_rows.observe(decoder.adapter, decoder.decode, im, base, reader.limit,
                                  scale=reader.zoom["scale"], area=reader.zoom["area"])
    checks = block_check.inspect(decoder.context, im, base, printed, limit=reader.limit, controls=False)
    opts, route = block_check.choose(im, base, cache["document_evidence"], extent,
                                     cache["paragraph_coverage"], printed, rows, checks)
    parent = spelling_priority.decide(opts, route, extent["reason"])
    result = None
    if eligible(parent):
        result = observe(decoder.context, im, parent, printed, checks, reader.limit, controls=False)
    return combine(parent, result, controls=False)


@torch.inference_mode()
def reproduce(ctx, reader, path, parent, limit):
    """A changed PP6 transcript means the original was eligible and did not hit its limit."""
    with Image.open(path) as f:
        im = f.convert("RGB")
    text = parent["choices"]["baseline"]
    if parent["choices"]["printed_agreement"] == text:
        raise ValueError("Missing proposal")
    base = dict(pred=text, n_tokens=len(ctx.encode(text)), at_limit=False)
    pred, _, info = printed_agreement.agree(ctx, reader, im, base, limit)
    printed = dict(pred=pred, **info)
    checks = block_check.inspect(ctx, im, base, printed, limit=limit, controls=False)
    return observe(ctx, im, parent, printed, checks, limit, controls=True)


def required(parent, item, cohort):
    d = item["texts"]
    return (
        d[PRIMARY] != d["local_first"] or d["spaced_major"] != d["block_major"]
        or (cohort == "mini" and d[PRIMARY] != parent["choices"]["block_check"])
    )


def memo(path, identity, generate, args, inputs):
    if not path.exists() and not args.cached:
        result = generate()
        save(path, dict(identity=identity, result=result, digest=fingerprint(result)))
    record = read(path)
    if record["identity"] != identity or fingerprint(record["result"]) != record["digest"]:
        raise ValueError(f"Invalid stored read: {path}")
    inputs[str(path)] = digest(path)
    return record["result"]


def compare_live(actual, reference):
    if (actual["counts"]["extra_reads"] != reference["counts"]["extra_reads"]
            or any(actual["texts"][k] != reference["texts"][k]
                   for k in ("baseline", "block_check", "local_first", PRIMARY, "spaced_major"))):
        raise ValueError("Independent run disagrees with the replay")


def summarize(rows, items, upstream):
    groups = defaultdict(list)
    keys = {r["sample_id"] for r in rows}
    if not keys or len(rows) != len(keys) or keys != items.keys():
        raise ValueError("Repeated or missing paragraphs")
    for row in rows:
        groups[(DATASETS | LOCAL)[row["source"]]].append(row)
    for dataset, part in groups.items():
        systems = defaultdict(dict)
        totals = Counter()
        for row in part:
            key = row["sample_id"]
            totals.update(items[key]["counts"])
            for k, v in items[key]["texts"].items():
                systems[k][key] = dict(pred=v)
        pairs = [("baseline", k, True) for k in systems]
        pairs += [("local_first", k + "_check", True) for k in VIEWS]
        pairs += [(k, PRIMARY, True) for k in (
            "block_check", "review", "padded_check", "frame_check", "printed_first"
        )]
        pairs += [("block_major", "spaced_major", True), (PRIMARY, "spaced_major", True)]
        scorer = upstream if dataset in (OMNI, REAL) else matrix_pair
        tag = {OMNI: "v16", REAL: "v15"}.get(dataset, "local_crop")
        for stat in measure(part, systems, scorer, pairs):
            yield dict(protocol=tag, **totals, **stat)


def receipts(args, inputs):
    pinned = {}
    for batch in ("new", "archive", "docs", "stress"):
        path = args.root / f"priority-{batch}.inputs.json"
        inputs[str(path)] = digest(path)
        spec = read(path)
        if spec["revisions"] != REVISIONS or digest(path.with_suffix("").with_suffix(".csv")) != spec["output"]:
            raise ValueError(f"Changed summary: {batch}")
        for k, v in spec["inputs"].items():
            if pinned.setdefault(k, v) != v or digest(k) != v:
                raise ValueError(f"Changed previous inputs: {k}")
    inputs.update(pinned)
    return pinned


def load_parents(cfg, args, model, pinned):
    source = copy(args)
    source.cached = True
    batches = {}
    for cohort in COHORTS:
        files = {}
        data = (previous.extra(cfg, source, model, files) if cohort == previous.EXTRA
                else previous.old(cfg, source, model, cohort, files))
        if any(pinned.get(k) != v for k, v in files.items()):
            raise ValueError(f"Different readings: {cohort}")
        batches[cohort] = data
    return batches


def model_outputs(cfg, args, model, batches, inputs):
    directory = args.output / model
    version = fingerprint(dict(
        protocol=protocol(cfg, model, args.device), code=digest(__file__),
        views=digest(scale.__file__), loader=digest(agreement.__file__),
    ))
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    outputs = defaultdict(dict)
    verification = []
    readers = None
    runner = None

    def rerun(image, old):
        nonlocal readers
        if readers is None:
            readers = agreement.readers(cfg, model, args.device)
        return reproduce(*readers, image, old, limit)

    def direct(image):
        nonlocal runner
        if runner is None:
            runner = FrozenReader(deepcopy(cfg), model, "paragraph", "revised", args.device)
        return transcribe_block(runner, image)

    for cohort, (rows, prior) in batches.items():
        triggered = 0
        for row in rows:
            key = row["sample_id"]
            image = Path(cfg["bench_root"]) / row["image"]
            stamp = inputs[str(image)] = digest(image)
            old = prior[key]
            extra = None
            if eligible(old):
                identity = dict(version=version, image=stamp, previous=fingerprint(old))
                path = directory / "views" / (fingerprint(identity) + ".json")
                extra = memo(path, identity, lambda: rerun(image, old), args, inputs)
                triggered += 1
            item = combine(old, extra)
            verify = required(old, item, cohort)
            if verify:
                verification.append((image, stamp, item))
            item["counts"]["verified"] = int(verify)
            outputs[cohort][key] = item
        print(model, cohort, len(rows), "paragraphs", triggered, "rechecks", flush=True)
    readers = None
    gc.collect()
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    for index, (image, stamp, expected) in enumerate(verification, 1):
        identity = dict(version=version, image=stamp)
        path = directory / "direct" / (stamp + ".json")
        actual = memo(path, identity, lambda: direct(image), args, inputs)
        compare_live(actual, expected)
        if index % 10 == 0 or index == len(verification):
            print(model, index, "of", len(verification), "direct comparisons", flush=True)
    return outputs


def run(args, cfg):
    inputs = {str(f): digest(f) for f in (args.config, __file__, previous.__file__, scale.__file__)}
    pinned = receipts(args, inputs)
    pair = upstream_pairs(args.upstream_root)
    results = []
    for m in MODELS:
        batches = load_parents(cfg, args, m, pinned)
        if args.plan:
            for cohort, (rows, data) in batches.items():
                print(m, cohort, len(rows), sum(eligible(v) for v in data.values()), flush=True)
            continue
        outputs = model_outputs(cfg, args, m, batches, inputs)
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        for cohort, (rows, _) in batches.items():
            for r in summarize(rows, outputs[cohort], pair):
                results.append(dict(cohort=cohort, model=m, **r))
    if not args.plan:
        dest = args.output / "scores.csv"
        print(write_table(results, dest), "paired contrasts")
        save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest),
                                                    revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/spaced-blocks"))
    cli.add_argument("--image", type=Path)
    cli.add_argument("--scope", choices=("word", "paragraph"), default="paragraph")
    cli.add_argument("--model", choices=MODELS)
    command = cli.add_mutually_exclusive_group()
    command.add_argument("--cached", action="store_true")
    command.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if not args.model or args.cached or args.plan:
            cli.error("Single-image mode needs one model and live inference")
        if args.scope == "word":
            ctx, reader = agreement.readers(cfg, args.model, args.device)
            with Image.open(args.image) as f:
                outcome = transcribe_word(ctx, reader, f.convert("RGB"))
        else:
            engine = FrozenReader(cfg, args.model, "paragraph", "revised", args.device)
            result = transcribe_block(engine, args.image)
            outcome = dict(pred=result["texts"][PRIMARY], extra_reads=result["counts"]["extra_reads"])
        print(json.dumps(outcome, ensure_ascii=False))
    elif args.model or args.scope != "paragraph":
        cli.error("Model and scope options only apply to --image")
    else:
        run(args, cfg)
