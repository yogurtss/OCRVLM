#!/usr/bin/env python3
"""Compare a single distributed word check with a conditional second read in complete paragraphs."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import gc
import json
from pathlib import Path
import string

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
import probe_spaced_blocks as prior
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import block_check, paragraph_rows, printed_agreement, spelling_priority
from ocr_mech.interventions.word_views import compact, word_views
from ocr_mech.metrics.behavior import distance
from ocr_mech.report.evidence_tables import MODELS


PRIMARY = "distributed"
SINGLE = {
    "local_first": "gap", "outside": "padded", PRIMARY: "spaced",
    "gap_trim": "gap", "outside_trim": "padded", "distributed_trim": "spaced",
    "closer": "spaced",
}
TWO = ("spaced_check", "two_trim")
POLICIES = (*SINGLE, *TWO)


def needed(parent):
    options = parent["choices"]
    return (
        (parent["route"] in {"original", "gap"} or parent["movable"])
        and options["printed_agreement"] != options["baseline"]
    )


def supports(method, edit, record):
    word = compact(record["pred"])
    if not word or "�" in word or record["truncated"]:
        return False
    if method.endswith("_trim") or method == "closer":
        word = word.strip(string.punctuation)
    if method == "closer":
        d = distance(word, edit["new"])
        return d <= 1 and d < distance(word, edit["old"])
    return word == edit["new"]


def decide(ctx, parent, edits, readings, method, limit):
    """Change only positions in the native OCR result, never in a grid re-read."""
    choices = parent["choices"]
    raw = choices["baseline"]
    fallback = choices["block_check"] if parent["movable"] else raw
    keep = []
    costs = 0
    for e, views in zip(edits, readings, strict=True):
        if not views:
            continue
        for name in (("gap", "spaced") if method in TWO else (SINGLE[method],)):
            costs += 1
            if supports(method, e, views[name]):
                keep.append(e)
                break
    text = prior.commit(ctx, raw, keep, limit) if keep else None
    return dict(pred=text or fallback, cost=costs, refused=int(bool(keep) and text is None))


def inspect(ctx, pixels, printed, parent, limit, *, methods):
    raw = parent["choices"]["baseline"]
    if printed["pred"] != parent["choices"]["printed_agreement"]:
        raise ValueError("Changed PP6 candidate")
    edits = block_check.checked_edits(dict(pred=raw, at_limit=False), printed)
    records = []
    for edit in edits:
        left, top, right, bottom = edit["box"]
        if not (0 <= left < right <= pixels.width and 0 <= top < bottom <= pixels.height):
            raise ValueError("Candidate out of bounds")
        crop = pixels.crop((left, top, right, bottom))
        views = {}
        if min(crop.size) >= 2:
            panels = word_views(crop)[0]
            for method in methods:
                for name in (("gap", "spaced") if method in TWO else (SINGLE[method],)):
                    if name not in views:
                        batch = ctx.prepare([panels[name]], "text")
                        views[name] = next(ctx.greedy(batch, limit=48))
                    if supports(method, edit, views[name]):
                        break
        records.append(views)
    decisions = {m: decide(ctx, parent, edits, records, m, limit) for m in methods}
    return dict(edits=edits, records=records, decisions=decisions)


@torch.inference_mode()
def transcribe(reader, path, method=PRIMARY):
    """One requested policy only. Do not require the archived control generations."""
    if reader.method != block_check.METHOD or reader.scope != "paragraph":
        raise ValueError("Expected the revised paragraph reader")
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
    # First obtain the unchanged whole-block route with no word edits accepted yet.
    blank = dict(records=[{} for _ in printed["edits"]], variants=dict(
        gap=dict(pred=base["pred"], accepted=0, rejected_budget=0)
    ))
    choices, route = block_check.choose(
        im, base, cache["document_evidence"], extent, cache["paragraph_coverage"], printed, rows, blank,
    )
    parent = spelling_priority.decide(choices, route, extent["reason"])
    if not needed(parent):
        return dict(pred=choices["block_check"], cost=0, refused=0)
    evidence = inspect(decoder.context, im, printed, parent, reader.limit, methods=[method])
    return evidence["decisions"][method]


@torch.inference_mode()
def reproduce(ctx, reader, image, parent, limit):
    text = parent["choices"]["baseline"]
    with Image.open(image) as fp:
        im = fp.convert("RGB")
    base = dict(pred=text, n_tokens=len(ctx.encode(text)), at_limit=False)
    pred, _, info = printed_agreement.agree(ctx, reader, im, base, limit)
    return inspect(ctx, im, dict(pred=pred, **info), parent, limit, methods=POLICIES)


def combine(parent, record):
    if needed(parent) != (record is not None):
        raise ValueError("Unexpected or missing word decisions")
    old = parent["choices"]
    texts = {k: old[k] for k in ("baseline", "review", "block_check", "printed_first")}
    costs, refused = {}, {}
    for name in POLICIES:
        d = record["decisions"][name] if record else dict(pred=old["block_check"], cost=0, refused=0)
        texts[name], costs[name], refused[name] = d["pred"], d["cost"], d["refused"]
    if old["local_first"] != texts["local_first"]:
        raise ValueError("Previously frozen gap-only result differs")
    if len({costs[m] for m in SINGLE}) != 1:
        raise ValueError("One-read controls performed unequal work")
    return dict(texts=texts, costs=costs, refused=refused, edits=record["edits"] if record else [])


def verify_previous(root, model, image, parent, value, inputs):
    expected = parent["choices"]["local_first"]
    if prior.eligible(parent):
        matches = [(path, data) for path, data in root[image]
                   if data["identity"]["previous"] == fingerprint(parent)]
        if len(matches) != 1:
            raise ValueError("Missing previous comparison")
        path, data = matches[0]
        if inputs[str(path)] != digest(path) or data["digest"] != fingerprint(data["result"]):
            raise ValueError("Previous evidence changed")
        expected = data["result"]["proposals"]["spaced"] or expected
        cost = data["result"]["counts"]["extra_reads"]
        if value["costs"]["spaced_check"] != value["costs"]["local_first"] + cost:
            raise ValueError("Second-read count changed")
    if expected != value["texts"]["spaced_check"]:
        raise ValueError(f"Different two-pass result for {model}")


def previous_reads(root, model):
    cache = {}
    for path in (root / "spaced-blocks" / model / "views").glob("*.json"):
        v = read(path)
        cache.setdefault(v["identity"]["image"], []).append((path, v))
    return cache


def run(args, cfg):
    earlier = args.root / "spaced-blocks/scores.csv"
    meta = earlier.with_suffix(".inputs.json")
    receipt = read(meta)
    if digest(earlier) != receipt["output"]:
        raise ValueError("Previous output changed")
    inputs = {str(file): digest(file) for file in
              (args.config, __file__, prior.__file__, prior.previous.__file__, earlier, meta)}
    pinned = prior.receipts(args, inputs)
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    for model in MODELS:
        batches = prior.load_parents(cfg, args, model, pinned)
        version = fingerprint(dict(protocol=protocol(cfg, model, args.device),
                                   driver=digest(__file__), parent=digest(prior.__file__)))
        scope = args.output / model
        old = previous_reads(args.root, model)
        pair = engine = None
        checks = []
        total = 0

        def produce():
            nonlocal pair
            if pair is None:
                pair = prior.agreement.readers(cfg, model, args.device)
            return reproduce(*pair, image, parent, limit)

        def direct():
            nonlocal engine
            if engine is None:
                engine = FrozenReader(deepcopy(cfg), model, "paragraph", "revised", args.device)
            return transcribe(engine, image)

        for cohort, (rows, parents) in batches.items():
            data = {}
            counts = Counter()
            for r in rows:
                k = r["sample_id"]
                parent = parents[k]
                proposal = needed(parent)
                counts["eligible"] += proposal
                if args.plan:
                    continue
                image = Path(cfg["bench_root"]) / r["image"]
                stamp = inputs[str(image)] = digest(image)
                if stamp != receipt["inputs"][str(image)]:
                    raise ValueError("Changed paragraph")
                result = None
                if proposal:
                    identity = dict(protocol=version, image=stamp, parent=fingerprint(parent))
                    path = scope / "words" / (fingerprint(identity) + ".json")
                    result = prior.memo(path, identity, produce, args, inputs)
                    total += 1
                    if total % 50 == 0:
                        print(model, total, "paragraph decisions", flush=True)
                value = combine(parent, result)
                verify_previous(old, model, stamp, parent, value, receipt["inputs"])
                counts["reads"] += value["costs"][PRIMARY]
                changed = value["texts"][PRIMARY] != value["texts"]["block_check"]
                if cohort == "mini" and changed:
                    checks.append((image, stamp, value))
                data[k] = dict(stamp=stamp, **value)
            if not args.plan:
                file = scope / (cohort + ".json")
                if not args.cached:
                    save(file, data)
                if read(file) != data:
                    raise ValueError("Summary does not reproduce stored decisions")
                inputs[str(file)] = digest(file)
            print(model, cohort, len(rows), dict(counts), flush=True)
        del pair
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        for i, (image, stamp, value) in enumerate(checks, 1):
            path = scope / "direct" / (stamp + ".json")
            actual = prior.memo(path, dict(protocol=version, image=stamp), direct, args, inputs)
            if actual != dict(pred=value["texts"][PRIMARY], cost=value["costs"][PRIMARY],
                              refused=value["refused"][PRIMARY]):
                raise ValueError("Single-image execution differs")
            if i % 10 == 0 or i == len(checks):
                print(model, i, "of", len(checks), "direct matches", flush=True)
        del engine
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        save(args.output / "inputs.json", dict(inputs=inputs, driver=digest(__file__),
                                              device=args.device))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/distributed"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--method", choices=POLICIES, default=PRIMARY)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--image", type=Path)
    args = cli.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if not args.model:
            cli.error("Supply --model with --image")
        reader = FrozenReader(cfg, args.model, "paragraph", "revised", args.device)
        print(json.dumps(transcribe(reader, args.image, args.method), ensure_ascii=False))
    elif args.model or args.method != PRIMARY:
        cli.error("--model and --method are only used in single-image mode")
    else:
        run(args, cfg)
