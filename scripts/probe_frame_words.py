#!/usr/bin/env python3
"""Check the frame veto against prior paragraphs. Restore missing strokes on two known words."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageOps
import torch
from transformers import AutoTokenizer

from benchmark_frozen_mini import fingerprint, protocol
import probe_checked
from probe_spaced_blocks import memo
import read_frame_words as guard
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.word_views import compact, word_views
from ocr_mech.metrics.target_spelling import iou, occurrences
from ocr_mech.report.evidence_tables import MODELS, write_table


CROP = "34b875a677bf44740a9e5e4b5fad8017b59339e306d630f34be975ab91331fac"
PAGE = "6382142e43d9c6615d348a20cdb8debe54c88d8869a3f6c21f3b6cfd02b268c0"
WORDS = (("chapter", "chanter", (94, 105, 134, 113)),
         ("simply", "simnly", (518, 105, 553, 113)))


def variants(crop, full, box):
    """Fix the observed letters, gap geometry and canvas. Change only the extra strip."""
    x, y, right, end = box
    if end != crop.height or full.width != crop.width or full.height <= end:
        raise ValueError("Expected a bottom cut and a taller copy of this region")
    if full.crop((0, 0, crop.width, end)).tobytes() != crop.tobytes():
        raise ValueError("Mismatched source pixels")
    original = crop.crop(box)
    rendered, setup = word_views(original)
    bg = tuple(setup["background"])
    below = full.crop((x, end, right, full.height))
    extended = full.crop((x, y, right, full.height))
    blank = ImageOps.expand(original, (0, 0, 0, below.height), fill=bg)
    mirror = blank.copy()
    mirror.paste(ImageOps.mirror(below), (0, original.height))
    flipped = blank.copy()
    flipped.paste(ImageOps.flip(below), (0, original.height))
    layouts = {"raw": [0, original.width],
               "gap": [0, setup["middle"], original.width], "spaced": setup["split"]}
    for layout, parts in layouts.items():
        gap = 0 if layout == "raw" else setup["gap"]
        for name, src in (("crop", original), ("blank", blank), ("mirror", mirror),
                          ("flip", flipped), ("real", extended)):
            out = Image.new("RGB", (original.width + gap, src.height), bg)
            for i, (a, b) in enumerate(zip(parts[:-1], parts[1:], strict=True)):
                offset = round(i*gap / max(len(parts)-2, 1))
                out.paste(src.crop((a, 0, b, src.height)), (a+offset, 0))
            ref = original if layout == "raw" else rendered[layout]
            if out.crop((0, 0, ref.width, ref.height)).tobytes() != ref.tobytes():
                raise ValueError("Changed original word")
            yield layout, name, out


def recover(reader, crop, full):
    ctx = reader.decoder.context
    aux = reader.decoder.line_ctc
    results = []
    for old, wrong, box in WORDS:
        for view, extra, image in variants(crop, full, box):
            item = next(ctx.greedy(ctx.prepare([image], "text"), limit=48))
            pair = [compact(item["pred"]), compact(aux.read(image)[0])]
            valid = not item["truncated"]
            results.append(dict(word=old, view=view, extra=extra,
                                vlm=pair[0], pp6=pair[1], truncated=int(not valid),
                                both_old=int(valid and pair == [old, old]),
                                both_wrong=int(valid and pair == [wrong, wrong])))
    return results


def analyze(ctx, size, sample, first, last, limit, summaries):
    raw, strict, checked = (last["texts"][k] for k in ("baseline", "spaced_check", "checked"))
    if raw != first["texts"]["baseline"] or strict != first["texts"]["spaced_check"]:
        raise ValueError("Changed parent")
    early, extra = first["edits"]["spaced_check"], last["edits"]["checked"]
    row = guard.protect(ctx, size, raw, strict, checked, early, extra, limit)
    active = guard.explain(raw, strict, checked, early, extra) if raw != checked else []
    spans = sample.get("spans", []) if sample["source"] == "chaos_bench_block" else []
    before, after = (sum(bool(occurrences(t, s["visible"])) for s in spans
                         if s["prior"] != s["visible"]) for t in (checked, row["pred"]))
    outside = sum(not any(iou(e["box"], s["bbox_crop"]) for s in spans)
                  for e in active or []) if spans else 0
    for tally in summaries:
        tally.update(n=1, original_changed=int(raw != checked), nonlocal_blocks=int(active is None),
                     local_edits=len(active or []), outside=outside,
                     changed=int(row["pred"] != checked), reverted=len(row["removed"]),
                     before=before, after=after, refused=int(row["refused"]))
    return dict(original=raw, strict=strict, checked=checked, **row)


def inputs_for_run(args, bench, inputs):
    base = args.root / "checked"
    receipt = base / "inputs.json"
    parents = read(receipt)
    if parents["driver"] != digest(probe_checked.__file__):
        raise ValueError("Changed main comparison")
    for p in (args.config, receipt, __file__, guard.__file__, probe_checked.__file__):
        inputs[str(p)] = digest(p)

    def verify(path):
        inputs[str(path)] = stamp = digest(path)
        if parents["inputs"][str(path)] != stamp:
            raise ValueError(f"Stale data at {path}")
        return path

    plan = read(verify(base / "plan.json"))
    labels = {}
    for group, keys in plan["panels"].items():
        for r in manifests(args.root, bench, group, verify):
            stamp = keys[r["sample_id"]]
            if digest(bench / r["image"]) != stamp:
                raise ValueError("Different paragraph")
            labels[stamp] = r
    if len(labels) != 876 or len(plan["panels"]["mini"]) != 216:
        raise ValueError("Missing paragraph evidence")
    data = {m: (read(verify(args.root/"ranked-v2"/m/"blocks.json")),
                read(verify(base/m/"blocks.json"))) for m in MODELS}
    return plan, labels, data


@torch.inference_mode()
def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    bench = Path(cfg["bench_root"])
    inputs, scores, results, pp6 = {}, [], [], {}
    plan, labels, data = inputs_for_run(args, bench, inputs)
    mini = set(plan["panels"]["mini"].values())
    source = bench / "raw/CHAOS-Bench/CHAOS-Bench/images/196.png"
    if digest(source) != PAGE:
        raise ValueError("Wrong source page")
    inputs[str(source)] = PAGE
    with Image.open(source) as page:
        full = page.convert("RGB").crop((0, 439, 631, 556))
    with Image.open(plan["images"][CROP]) as fp:
        crop = fp.convert("RGB")
    for model, (first, last) in data.items():
        settings = protocol(cfg, model, args.device)
        stamp = fingerprint(dict(settings=settings, script=digest(__file__), guard=digest(guard.__file__)))
        tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
        ctx = SimpleNamespace(tok=tok, encode=lambda s: tok.encode(s, add_special_tokens=False))
        limit = cfg["runtime"]["max_new_tokens"]["text"]
        totals = {k: Counter() for k in ("mini", "targets", "ordinary")}
        live = {}

        def load():
            if model not in live:
                live[model] = guard.FrameReader(deepcopy(cfg), model, "paragraph", args.device)
            return live[model]

        for key, item in labels.items():
            path = Path(plan["images"][key])
            inputs[str(path)] = digest(path)
            if inputs[str(path)] != key:
                raise ValueError("Changed image")
            groups = [totals["targets" if item["source"] == "chaos_bench_block" else "ordinary"]]
            if key in mini:
                groups.append(totals["mini"])
            with Image.open(path) as fp:
                trial = analyze(ctx, fp.size, item, first[key], last[key], limit, groups)
            if trial["route"] == "revert" or key == CROP:
                cached = memo(args.output/model/(key+".json"), dict(image=key, setup=stamp),
                              lambda: load().read(path), args, inputs)
                if any(cached[k] != v for k, v in trial.items()):
                    raise ValueError("Replayed veto differs from the image-only run")
        readings = memo(args.output/model/"words.json", dict(image=CROP, source=PAGE, setup=stamp),
                        lambda: recover(load(), crop, full), args, inputs)
        for item in readings:
            key = tuple(item[k] for k in ("word", "view", "extra"))
            if pp6.setdefault(key, item["pp6"]) != item["pp6"]:
                raise ValueError("Different PP6 output")
            results.append(dict(model=model, **item))
        scores.extend(dict(model=model, group=g, **t) for g, t in totals.items())
        print(model, totals, flush=True)
        live.clear()
        probe_checked.exhaustive.release(args)
    outputs = {}
    for name, rows in (("scores", scores), ("recovery", results)):
        path = args.output/(name+".csv")
        write_table(rows, path)
        outputs[path.name] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/frame-words"))
    cli.add_argument("--cached", action="store_true")
    opts = cli.parse_args()
    if opts.device.startswith("cuda") and not opts.cached:
        torch.cuda.set_device(opts.device)
    run(opts)
