#!/usr/bin/env python3
"""Only recheck an eligible letter on a blank frame when the spaced read abstained."""

from argparse import ArgumentParser
from collections import Counter
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
import probe_word_agreement as agree
import probe_word_scale as scale
from probe_word_regions import load_image
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import word_literal, word_support
from ocr_mech.interventions.word_views import compact, word_views
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table


VIEWS = ("frame", "padded", "spaced")


def needs_second(old):
    raw, aux, gap = old["raw"], old["auxiliary"], old["gap"]
    if not word_support.proposed(raw, aux):
        return False
    if gap is None:
        raise ValueError("Missing initial gap read")
    return word_literal.decide(raw, aux, gap) == compact(raw["pred"])


def choices(old, extra):
    raw, aux = old["raw"], old["auxiliary"]
    active = needs_second(old)
    if active != bool(extra) or (active and set(extra) != set(VIEWS)):
        raise ValueError("Missing or unexpected fallback reading")
    first = word_literal.decide(raw, aux, old["gap"])
    result = dict(raw=compact(raw["pred"]), pp6=aux, gap_once=first)
    for name in VIEWS:
        result[name] = word_literal.decide(raw, aux, extra[name]) if active else first
    return result


def observe(ctx, image, controls=True):
    view = scale.frame(image, scale.step_size(ctx))
    result = {"frame": scale.capture(ctx, view, [6, 32])[0]}
    if controls:
        views, _ = word_views(image)
        for name in VIEWS[1:]:
            result[name] = scale.capture(ctx, views[name])[0]
    return result


@torch.inference_mode()
def transcribe(ctx, reader, image):
    raw = next(ctx.greedy(ctx.prepare([image], "text"), limit=scale.MAX_TOKENS))
    aux = compact(reader.read(image)[0])
    if not word_support.proposed(raw, aux):
        return compact(raw["pred"])
    gap = word_literal.read_gap(ctx, image)
    old = dict(raw=raw, auxiliary=aux, gap=gap)
    if needs_second(old):
        return word_literal.decide(raw, aux, observe(ctx, image, False)["frame"])
    return word_literal.decide(raw, aux, gap)


def results(rows, data, flags, known):
    """Include all abstentions and resample whole source pages."""
    if not rows or not (len(rows) == len(data) == len(flags) == len({r["sample_id"] for r in rows})):
        raise ValueError("Missing or repeated word")
    groups = {"all": list(range(len(rows)))}
    if len({r["kind"] for r in rows}) > 1:
        for kind in sorted({r["kind"] for r in rows}):
            groups[kind] = [i for i, r in enumerate(rows) if r["kind"] == kind]
    if known:
        groups["in_layout"] = [i for i, r in enumerate(rows) if r["sample_id"] in known]
        groups["outside_layout"] = [i for i, r in enumerate(rows) if r["sample_id"] not in known]
        if len(groups["in_layout"]) != 108 or len(groups["outside_layout"]) != 16:
            raise ValueError("Unexpected layout group")
    for label, ids in groups.items():
        subset = [rows[i] for i in ids]
        preds = [data[i] for i in ids]
        observed = Counter()
        for i in ids:
            observed.update(flags[i])
        tests = [("raw", k) for k in data[0]]
        tests.extend(("gap_once", k) for k in VIEWS)
        tests.extend((k, "frame") for k in ("pp6", "padded", "spaced"))
        for before, after in tests:
            yield dict(kind=label, **observed, **differences(subset, preds, before, after))


def check_file(path, pinned, inputs):
    actual = digest(path)
    if actual != pinned[str(path)]:
        raise ValueError(f"Prior word observations changed: {path}")
    inputs[str(path)] = actual
    return read(path)


def surfaces(batch, observations):
    """Remove the previously defined literal wrapper, preserving case, whitespace policy and digits."""
    formatted = []
    for obs in observations:
        item = {}
        for k in ("raw", "frame"):
            x = compact(obs[k]["pred"])
            item[k] = x
            item[k + "_literal"] = x if obs[k]["truncated"] else word_literal.literal(x)
        formatted.append(item)
    for a, b in [("raw", "raw"), ("raw", "raw_literal"), ("raw", "frame"),
                 ("frame", "frame_literal"), ("raw_literal", "frame_literal")]:
        yield differences(batch, formatted, a, b)


@torch.inference_mode()
def run(args, cfg):
    root = args.root
    bench = Path(cfg["bench_root"])
    inputs = {str(f): digest(f) for f in (args.config, __file__, scale.__file__, agree.__file__)}
    subsets, layouts, _ = scale.collect(bench, inputs)
    groups = {name: agree.roster(bench, name) for name in (*agree.SUITES, "extra_form")}
    groups["case_controls"] = subsets["case_controls"]
    keys = [r["sample_id"] for rows in groups.values() for r in rows]
    if len(keys) != 2042 or len(set(keys)) != len(keys):
        raise ValueError("Expected 2042 word boxes")
    for group in groups:
        path = bench / "word_regions" / (group + ".jsonl")
        inputs[str(path)] = digest(path)
    pinned = {}
    for source in ["word-agreement/effects", "case-transfer/scores", "word-scale/scores"]:
        path = root / (source + ".inputs.json")
        inputs[str(path)] = digest(path)
        for k, value in read(path)["inputs"].items():
            if pinned.setdefault(k, value) != value:
                raise ValueError("Incompatible prior runs")
    rows, diagnostics = [], []
    for model in MODELS:
        ctx = None
        stamp = fingerprint(dict(reader=protocol(cfg, model, args.device), driver=digest(__file__),
                                 geometry=digest(scale.__file__)))
        previously = {}
        for name, batch in subsets.items():
            items = []
            for r in batch:
                key = r["sample_id"]
                src = root / "word-scale" / model / (key + ".json")
                prior = check_file(src, pinned, inputs)
                if prior["spec"]["key"] != key or prior["spec"]["pixels"] != r["pixel_sha256"]:
                    raise ValueError("Prior word identity changed")
                items.append(prior["result"])
                previously[key] = prior["result"]["frame"]
            for row in surfaces(batch, items):
                diagnostics.append(dict(model=model, suite=name, **row))
        for name, batch in groups.items():
            flags, data = [], []
            for r in batch:
                key = r["sample_id"]
                image = load_image(bench, r)
                special = name == "case_controls"
                folder = root / "case-transfer" if special else root / "word-agreement" / name
                source = folder / model / (key + ".json")
                prior = check_file(source, pinned, inputs)
                spec = prior["spec" if special else "protocol"]
                if spec["sample"] != key or spec["pixels"] != r["pixel_sha256"]:
                    raise ValueError("Prior view mismatch")
                old = prior["result" if special else "item"]
                additional = needs_second(old)
                note = dict(gap_reads=int(word_support.proposed(old["raw"], old["auxiliary"])),
                            extra_reads=int(additional), rechecked=0, text_drift=0, id_drift=0)
                extra = None
                if additional:
                    path = args.output / model / (key + ".json")
                    ident = dict(protocol=stamp, source=inputs[str(source)], key=key)
                    if not path.exists() and not args.cached:
                        if ctx is None:
                            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                                raise ValueError("Unfrozen word reader")
                        obs = observe(ctx, image)
                        save(path, dict(identity=ident, views=obs, checksum=fingerprint(obs)))
                    record = read(path)
                    extra = record["views"]
                    if record["identity"] != ident or record["checksum"] != fingerprint(extra):
                        raise ValueError(f"Unexpected fallback record at {path}")
                    inputs[str(path)] = digest(path)
                    if key in previously:
                        prior_read = previously[key]
                        current = extra["frame"]
                        note.update(rechecked=1, text_drift=int(prior_read["pred"] != current["pred"]),
                                    id_drift=int(prior_read["ids"] != current["ids"]))
                flags.append(note)
                data.append(choices(old, extra))
            for row in results(batch, data, flags, layouts if name == "siblings" else None):
                rows.append(dict(model=model, suite=name, **row))
            print(model, name, len(batch), sum(t["extra_reads"] for t in flags), "extra", flush=True)
        del ctx
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    primary = args.output / "scores.csv"
    surfaces_file = args.output / "literal.csv"
    print(write_table(rows, primary), "paired comparisons",
          write_table(diagnostics, surfaces_file), "format comparisons")
    save(primary.with_suffix(".inputs.json"),
         dict(inputs=inputs, output=digest(primary), literal=digest(surfaces_file)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/word-fallback"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=MODELS, default="paddle18")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image is None:
        run(args, cfg)
    elif args.cached:
        parser.error("Single-image mode requires actual inference")
    else:
        context, aux = agree.readers(cfg, args.model, args.device)
        with Image.open(args.image) as f:
            pred = transcribe(context, aux, f.convert("RGB"))
        print(json.dumps(dict(pred=pred), ensure_ascii=False))
