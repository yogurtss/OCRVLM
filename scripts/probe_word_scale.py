#!/usr/bin/env python3
"""Vary word scale and blank surroundings separately using each frozen reader's own grid."""

from argparse import ArgumentParser
from collections import Counter
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
import build_case_controls as ordinary
import probe_word_canvas as canvas
from probe_word_controls import manifest
from probe_word_regions import load_image
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.word_literal import decide, literal
from ocr_mech.interventions.word_views import compact
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table


SIZES = dict(siblings=108, repeat=136, changed=110, regular=110, case_controls=294, numbers=140)
MAX_TOKENS = 48


def background(word, size, location=None):
    """Pad a crop without moving a pixel inside the word."""
    w, h = size
    x, y = location if location is not None else ((w - word.width) // 2, (h - word.height) // 2)
    if x < 0 or y < 0 or word.width + x > w or word.height + y > h:
        raise ValueError("Word does not fit")
    image = Image.new("RGB", size, "white")
    image.paste(word, (x, y))
    return image


def frame(word, step, height=1, multiple=1):
    """Letterbox the complete word at a fixed height, subject to a maximum width."""
    if min(step, height, multiple) < 1 or height > 6 * multiple:
        raise ValueError("Unexpected frame geometry")
    size = (32 * step * multiple, 6 * step * multiple)
    scale = min(step * height / word.height, size[0] / word.width)
    dims = tuple(max(1, round(x * scale)) for x in word.size)
    return background(word.resize(dims, Image.Resampling.BICUBIC), size)


def patch_grid(batch, merge):
    """Group Paddle's raster patches or Ovis's already grouped patches by visual cell."""
    (t, h, w), = batch["image_grid_thw"].tolist()
    x = batch["pixel_values"]
    if t != 1 or h % merge or w % merge or len(x) != h * w:
        raise ValueError("Unexpected single-image grid")
    if x.ndim == 4:
        x = x.reshape(h // merge, merge, w // merge, merge, -1).transpose(1, 2)
    elif x.ndim != 2:
        raise ValueError("Unknown patch order")
    return x.reshape(h // merge, w // merge, -1)


def verify_patches(small, large):
    if (small.shape[:2] != (6, 32) or large.shape[:2] != (12, 64)
            or not torch.equal(small, large[3:9, 16:48])):
        raise ValueError("The extra border changed preprocessed image patches")


def capture(ctx, image, expected=None):
    batch = ctx.prepare([image], "text")
    pixels = patch_grid(batch, ctx.proc.image_processor.merge_size)
    size = list(pixels.shape[:2])
    if expected is not None and size != expected:
        raise ValueError("Processor changed the intended grid")
    return dict(next(ctx.greedy(batch, limit=MAX_TOKENS)), grid=size), pixels


def step_size(ctx):
    proc = ctx.proc.image_processor
    return int(proc.patch_size * proc.merge_size)


@torch.inference_mode()
def observe(ctx, word, layout=None):
    step = step_size(ctx)
    data = {"raw": capture(ctx, word)[0]}
    data["frame"], tiny = capture(ctx, frame(word, step), [6, 32])
    if layout is not None:
        size, location = layout
        data["placed"], _ = capture(ctx, background(word, size, location))
        data["center"], _ = capture(ctx, background(word, size), data["placed"]["grid"])
        data["large1"], low = capture(ctx, frame(word, step, 1, 2), [12, 64])
        verify_patches(tiny, low)
        data["large2"], _ = capture(ctx, frame(word, step, 2, 2), [12, 64])
        data["small4"], high = capture(ctx, frame(word, step, 4, 1), [6, 32])
        data["large4"], big = capture(ctx, frame(word, step, 4, 2), [12, 64])
        verify_patches(high, big)
    return data


def collect(bench, inputs):
    cases = {}
    blocks = bench / "sibling_blocks" / "manifest.jsonl"
    words = manifest(bench, "siblings")
    word_index = {(r["group_id"], tuple(r["meta"]["page_box"])): r for r in words}
    design = read(canvas.LOCK)
    if (design["file"] != digest(blocks) or design["parent"] != digest(canvas.PARENT)
            or len(word_index) != len(words)):
        raise ValueError("Changed sibling blocks")
    layouts, sources = {}, {}
    cases["siblings"] = []
    for b in read_rows(blocks):
        x, y, u, v = b["meta"]["crop_box"]
        for r, (a, c, right, bottom) in canvas.match(b, word_index):
            key = r["sample_id"]
            image = load_image(bench, r)
            if key in layouts or image.size != (right - a, bottom - c):
                raise ValueError("Unexpected target geometry")
            layouts[key] = [[u - x, v - y], [a, c]]
            sources[key] = b["sample_id"]
            cases["siblings"].append(r)
    cases["repeat"] = manifest(bench, "repeat")
    matched = manifest(bench, "matched_repeat")
    for kind in ("changed", "regular"):
        cases[kind] = [r for r in matched if r["kind"] == kind]
    controls = bench / "word_regions" / (ordinary.NAME + ".jsonl")
    lock = read(ordinary.LOCK)
    if lock["file"] != digest(controls) or lock["parent"] != digest(ordinary.PARENT):
        raise ValueError("Changed FUNSD controls")
    cases["case_controls"] = read_rows(controls)
    cases["numbers"] = [r for r in manifest(bench, "controls") if r["kind"] == "numbers"]
    keys = [r["sample_id"] for rows in cases.values() for r in rows]
    if {k: len(v) for k, v in cases.items()} != SIZES or len(set(keys)) != len(keys):
        raise ValueError("Incomplete or repeated word selection")
    paths = [blocks, controls, canvas.LOCK, canvas.PARENT, ordinary.LOCK, ordinary.PARENT]
    paths += [bench / "word_regions" / (k + ".jsonl")
              for k in ["repeat", "matched_repeat", "siblings", "controls"]]
    inputs.update({str(f): digest(f) for f in paths})
    return cases, layouts, sources


def historical(root, suite, row, model, sources, pinned, inputs):
    if suite in ("changed", "regular"):
        return None

    def verified(path):
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != pinned[str(path)]:
            raise ValueError("Changed historical output")
        return read(path)

    k = row["sample_id"]
    if suite == "case_controls":
        old = verified(root / "case-transfer" / model / (k + ".json"))["result"]
    else:
        group = "controls" if suite == "numbers" else suite
        old = verified(root / "word-agreement" / group / model / (k + ".json"))["item"]
    if suite == "siblings":
        block = verified(root / "word-canvas" / model / (sources[k] + ".json"))["item"]
        old["placed"] = block["targets"][k]["isolated"]["pred"]
    return old


def summary(suite, rows, results, archive):
    texts, drift = [], Counter()
    for obs, past in zip(results, archive, strict=True):
        item = {k: compact(v["pred"]) for k, v in obs.items()}
        if past is not None:
            base, aux = past["raw"], past["auxiliary"]
            drift["raw_drift"] += (obs["raw"]["pred"] != base["pred"])
            drift["id_drift"] += (obs["raw"]["ids"] != base["ids"])
            if "placed" in past:
                drift["placed_drift"] += obs["placed"]["pred"] != past["placed"]
            # For both confirmations preserve the previously measured raw arm and eligibility.
            item.update(previous=compact(base["pred"]), pp6=aux,
                        gap=decide(base, aux, past["gap"]), confirmed=decide(base, aux, obs["frame"]))
        texts.append(item)
    contrasts = [("raw", method) for method in results[0]]
    if suite == "siblings":
        contrasts.extend([("placed", "center"), ("frame", "large1"), ("small4", "large4"),
                          ("frame", "small4"), ("large1", "large4"), ("frame", "large2")])
    if archive[0] is not None:
        contrasts.extend([("previous", t) for t in ("pp6", "gap", "confirmed")])
        contrasts.append(("gap", "confirmed"))
    for ref, method in contrasts:
        stats = differences(rows, texts, ref, method)
        groups = Counter()
        extra = Counter()
        for row, words, obs in zip(rows, texts, results, strict=True):
            a, b, gt = words[ref], words[method], row["gt"]
            groups[row["group_id"]] += int(b == gt) - int(a == gt)
            extra["casefold_exact"] += b.casefold() == gt.casefold()
            extra["case_only"] += b != gt and b.casefold() == gt.casefold()
            extra["after_format"] += literal(b).casefold() == gt.casefold()
            extra["case_or_format_rescued"] += a != gt == b and literal(a).casefold() == gt.casefold()
            extra["case_or_format_harmed"] += a == gt != b and literal(b).casefold() == gt.casefold()
            if method in obs:
                raw = obs[method]["pred"]
                extra["literal_exact"] += raw == gt
                extra["contains"] += gt in raw
                extra["limits"] += obs[method]["truncated"]
        record = dict(suite=suite, **stats, **extra, **drift)
        if suite != "siblings" and (ref, method) == ("raw", "frame"):
            record["test"] = exchange(groups.values())
        yield record


def paired_words(cases, output):
    pool = {}
    for name in ("regular", "changed"):
        for r, item in zip(cases[name], output[name], strict=True):
            pair = pool.setdefault(r["meta"]["pair"], {})
            if name in pair:
                raise ValueError("Repeated member")
            pair[name] = (r, item)
    if len(pool) != SIZES["regular"] or any(len(pair) != 2 for pair in pool.values()):
        raise ValueError("Missing matched words")
    for method in ("raw", "frame"):
        counts = Counter()
        for pair in pool.values():
            (r, a), (s, b) = pair["regular"], pair["changed"]
            if (r["gt"], r["alternative"], r["group_id"]) != (s["alternative"], s["gt"], s["group_id"]):
                raise ValueError("Incorrect pairing")
            x, y = compact(a[method]["pred"]), compact(b[method]["pred"])
            counts["both_correct"] += x == r["gt"] and y == s["gt"]
            counts["both_regular"] += x == y == r["gt"]
            counts["both_changed"] += x == y == s["gt"]
            counts["different"] += x != y
        yield dict(method=method, n=len(pool), **counts)


def adjust(records):
    target = [r for r in records if "test" in r]
    if ({(r["model"], r["suite"]) for r in target} !=
            {(m, s) for s in SIZES if s != "siblings" for m in MODELS} or len(target) != 15):
        raise ValueError("Incorrect paired family")
    probabilities = [r.pop("test") for r in target]
    for r, p, q in zip(target, probabilities, holm(probabilities), strict=True):
        r.update(p_exact=str(p), p=float(p), p_holm=float(q))


def run(args, cfg):
    inputs = {str(f): digest(f) for f in [args.config, __file__, canvas.__file__]}
    bench = Path(cfg["bench_root"])
    cases, layouts, sources = collect(bench, inputs)
    pinned = {}
    for name in ["word-agreement/effects", "word-canvas/scores", "case-transfer/scores"]:
        path = args.root / (name + ".inputs.json")
        inputs[str(path)] = digest(path)
        for k, value in read(path)["inputs"].items():
            if pinned.setdefault(k, value) != value:
                raise ValueError("Historical input mismatch")
    rows, pairs = [], []
    for model in MODELS:
        identity = fingerprint(dict(base=protocol(cfg, model, args.device), driver=digest(__file__)))
        ctx = None
        generated = {}
        for suite, batch in cases.items():
            data, archived = [], []
            for i, row in enumerate(batch, 1):
                key = row["sample_id"]
                image = load_image(bench, row)
                layout = layouts.get(key)
                spec = dict(model=identity, pixels=row["pixel_sha256"], key=key, layout=layout)
                path = args.output / model / (key + ".json")
                if not path.exists() and not args.cached:
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected frozen inference")
                    result = observe(ctx, image, layout)
                    save(path, dict(spec=spec, result=result, checksum=fingerprint(result)))
                record = read(path)
                if record["spec"] != spec or record["checksum"] != fingerprint(record["result"]):
                    raise ValueError(f"Changed word or grid in {path}")
                inputs[str(path)] = digest(path)
                data.append(record["result"])
                archived.append(historical(args.root, suite, row, model, sources, pinned, inputs))
                if i % 25 == 0 or i == len(batch):
                    print(model, suite, i, "of", len(batch), flush=True)
            generated[suite] = data
            rows.extend(dict(model=model, **r) for r in summary(suite, batch, data, archived))
        pairs.extend(dict(model=model, **r) for r in paired_words(cases, generated))
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    adjust(rows)
    dest = args.output / "scores.csv"
    pair_file = args.output / "pairs.csv"
    print(write_table(rows, dest), "contrasts", write_table(pairs, pair_file), "paired summaries")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest), pairs=digest(pair_file)))


@torch.inference_mode()
def transcribe(cfg, model, device, image):
    ctx = line_context(cfg["models"][model], cfg["runtime"], device)
    reading, _ = capture(ctx, frame(image, step_size(ctx)), [6, 32])
    return compact(reading["pred"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/word-scale"))
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=MODELS, default="paddle18")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image is None:
        run(args, cfg)
    else:
        if args.cached:
            parser.error("Single-word mode requires inference")
        with Image.open(args.image) as im:
            result = transcribe(cfg, args.model, args.device, im.convert("RGB"))
        print(json.dumps(dict(pred=result), ensure_ascii=False))
