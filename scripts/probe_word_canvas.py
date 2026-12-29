#!/usr/bin/env python3
"""Read, isolate or erase the same 108 spelling targets on unchanged paragraph canvases."""

from argparse import ArgumentParser
from copy import deepcopy
import gc
from hashlib import sha256
from pathlib import Path
import re

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
from build_sibling_blocks import LOCK, PARENT
from run_hncd_config import load_config
from ocr_mech.adapters.ctc import LineCTC, REVISION
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.sibling_blocks import within
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions.printed_words import locate_words
from ocr_mech.interventions.word_consensus import complete
from ocr_mech.interventions.word_views import compact
from ocr_mech.metrics.dataset_scores import paired_ci
from ocr_mech.report.evidence_tables import MODELS, write_table


def match(block, index):
    x, y, *_ = block["meta"]["crop_box"]
    linked = []
    for span in block["spans"]:
        a, b, c, d = span["bbox_crop"]
        key = block["group_id"], (a + x, b + y, c + x, d + y)
        r = index[key]
        if (span["visible"], span["prior"]) != (r["gt"], r["alternative"]):
            raise ValueError("Inconsistent target")
        linked.append((r, (a, b, c, d)))
    return linked


def canvases(image, box, pixels):
    if image.mode != "RGB" or not within(box, (0, 0, *image.size)):
        raise ValueError("Invalid box")
    region = image.crop(box)
    if sha256(region.tobytes()).hexdigest() != pixels:
        raise ValueError("Different word pixels")
    only = Image.new("RGB", image.size, "white")
    only.paste(region, box)
    blank = image.copy()
    blank.paste((255, 255, 255), box)
    return {"isolated": only, "erased": blank}


def matches(text, word):
    return bool(re.search(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", text))


def score(samples):
    if not samples or len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Expected distinct targets")
    pairs = [("block", b) for b in samples[0]["variants"]]
    pairs += [("isolated", "word"), ("block_check", "local_first"),
              ("pp6_block", "local_first"), ("pp6_block", "printed_agreement"),
              ("word_raw", "word")]
    n = len(samples)
    for ref, name in pairs:
        a, b = [], []
        both = prior = whole = exact = limits = 0
        for r in samples:
            gt, common = r["gt"], r["alternative"]
            old, new = (r["variants"][m] for m in (ref, name))
            a.append((r["group"], int(gt in old), 1))
            b.append((r["group"], int(gt in new), 1))
            prior += common in new
            both += common in new and gt in new
            whole += matches(new, gt)
            exact += new == gt
            limits += r["limits"].get(name, 0)
        transitions = [y[1] - x[1] for x, y in zip(a, b, strict=True)]
        low, high = paired_ci(a, b)
        hits = sum(x[1] for x in b)
        yield dict(
            reference=ref, method=name, n=n, groups=len({s["group"] for s in samples}),
            visible=hits, whole=whole, visible_only=hits - both, prior_only=prior - both, both=both,
            neither=n - hits - prior + both, exact=exact, visible_rate=hits / n,
            at_limit=limits if name in samples[0]["limits"] else "",
            wins=transitions.count(1), losses=transitions.count(-1),
            delta=sum(transitions) / n, ci_low=low, ci_high=high,
            block_drift=len({s["block_id"] for s in samples if s["drift"]}),
            drifted_targets=sum(s["drift"] for s in samples),
        )


def observe(decoder, image, limit, expected=None):
    meta = dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
    batch = decoder.adapter.prepare(image, meta)
    grid = batch["image_grid_thw"].tolist()
    if expected is not None and grid != expected:
        raise ValueError("Canvas intervention changed the processor grid")
    pred, n, _ = decoder.decode(batch, "text", limit, "baseline")
    return dict(pred=pred, at_limit=n >= limit, grid=grid)


def checked(path, hashes, inputs):
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != hashes[str(path)]:
        raise ValueError("Original outputs changed")
    return read(path)["item"]


@torch.inference_mode()
def evaluate(args, cfg, model, blocks, index, history, inputs):
    folder = args.root / "word-canvas" / model
    stamp = dict(
        system=protocol(cfg, model, args.device), driver=digest(__file__), pp6=REVISION,
        selection=digest(LOCK),
    )
    f = folder / "settings.json"
    if not f.exists() and not args.cached:
        save(f, stamp)
    if read(f) != stamp:
        raise ValueError("Canvas protocol changed")
    inputs[str(f)] = digest(f)
    decoder = reader = None
    outputs = {}
    root = Path(cfg["bench_root"])
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    for i, block in enumerate(blocks, 1):
        bid = block["sample_id"]
        image = root / block["image"]
        with Image.open(image) as source:
            rgb = source.convert("RGB")
        if sha256(rgb.tobytes()).hexdigest() != block["pixel_sha256"]:
            raise ValueError("Changed block image")
        path = folder / (bid + ".json")
        targets = match(block, index)
        views = {r["sample_id"]: canvases(rgb, box, r["pixel_sha256"]) for r, box in targets}
        identity = dict(system=inputs[str(f)], pixels=block["pixel_sha256"], id=bid)
        if not path.exists() and not args.cached:
            if decoder is None:
                decoder = FrozenReader(deepcopy(cfg), model, "paragraph", "baseline", args.device).decoder
                reader = LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
                if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
                    raise ValueError("PP6 must be frozen")
            base = observe(decoder, rgb, limit)
            item = dict(block=base, pp6=complete(locate_words(reader, rgb)), targets={
                k: {v: observe(decoder, src, limit, base["grid"]) for v, src in variants.items()}
                for k, variants in views.items()
            })
            save(path, dict(identity=identity, item=item, digest=fingerprint(item)))
        entry = read(path)
        item = entry["item"]
        if entry["identity"] != identity or entry["digest"] != fingerprint(item):
            raise ValueError("Different intervention output")
        inputs[str(path)] = digest(path)
        outputs[bid] = item
        if i % 10 == 0 or i == len(blocks):
            print(model, i, "of", len(blocks), flush=True)
    del decoder, reader
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()
    samples = []
    for block in blocks:
        bid = block["sample_id"]
        item = outputs[bid]
        result = checked(args.root / "sibling-blocks" / model / (bid + ".json"), history, inputs)
        choices = result["choices"]
        for r, box in match(block, index):
            key = r["sample_id"]
            direct = checked(args.root / "word-agreement/siblings" / model / (key + ".json"),
                             history, inputs)
            isolated = dict(block=item["block"], **item["targets"][key])
            if any(v["grid"] != item["block"]["grid"] for v in isolated.values()):
                raise ValueError("Changed word grid")
            vals = {k: v["pred"] for k, v in isolated.items()}
            word = direct["raw"]
            vals.update(word_raw=word["pred"], word=compact(word["pred"]), pp6_word=direct["auxiliary"],
                        pp6_block=item["pp6"])
            vals.update({k: choices[k] for k in ("printed_agreement", "block_check", "local_first")})
            limits = {k: v["at_limit"] for k, v in isolated.items()}
            limits.update(word=word["truncated"], word_raw=word["truncated"])
            samples.append(dict(
                id=key, block_id=bid, group=r["group_id"], gt=r["gt"], alternative=r["alternative"],
                variants=vals, limits=limits, drift=vals["block"] != choices["baseline"],
            ))
    if len(samples) != 108:
        raise ValueError("Expected all targets")
    yield from score(samples)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    root = Path(cfg["bench_root"])
    word_path = root / "word_regions/siblings.jsonl"
    block_path = root / "sibling_blocks/manifest.jsonl"
    if digest(word_path) != read(PARENT)["sets"]["siblings"]["digest"] or (
        digest(block_path) != read(LOCK)["file"] or read(LOCK)["parent"] != digest(PARENT)
    ):
        raise ValueError("Different selected words")
    words = read_rows(word_path)
    word_index = {(r["group_id"], tuple(r["meta"]["page_box"])): r for r in words}
    blocks = read_rows(block_path)
    if (len(word_index), len(blocks)) != (124, 103):
        raise ValueError("Different unit counts")
    inputs = {str(f): digest(f) for f in (word_path, block_path, args.config, LOCK, PARENT)}
    history = {}
    for suffix in ("word-agreement/effects.inputs.json", "priority-new.inputs.json"):
        path = args.root / suffix
        inputs[str(path)] = digest(path)
        for file, sha in read(path)["inputs"].items():
            if history.setdefault(file, sha) != sha:
                raise ValueError("Inconsistent history")
    dest = args.root / "word-canvas/scores.csv"
    results = [dict(model=m, **r) for m in MODELS
               for r in evaluate(args, cfg, m, blocks, word_index, history, inputs)]
    print(write_table(results, dest), "matched word comparisons")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))
