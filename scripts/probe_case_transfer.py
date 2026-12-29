#!/usr/bin/env python3
"""Identify case-only word changes with a frozen VLM and an optional auxiliary reader."""

from argparse import ArgumentParser
from collections import Counter
import gc
import json
from pathlib import Path

from PIL import Image
import torch

from benchmark_frozen_mini import fingerprint, protocol
from build_case_controls import LOCK, NAME, PARENT
from probe_word_agreement import readers
from probe_word_regions import load_image
from run_hncd_config import load_config
from ocr_mech.adapters import context_lines, ctc
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import word_agreement as policy, word_views
from ocr_mech.interventions.word_views import compact
from ocr_mech.metrics import case_transfer
from ocr_mech.report.evidence_tables import MODELS, write_table


def case_candidate(raw, candidate):
    base = compact(raw["pred"])
    return (not raw["truncated"] and policy.letters(base) and policy.letters(candidate)
            and base != candidate and base.lower() == candidate.lower())


def single(raw, view):
    other = compact(view["pred"])
    if not view["truncated"] and case_candidate(raw, other):
        return other
    return compact(raw["pred"])


def decisions(raw, auxiliary, gap, padded):
    eligible = policy.triggers(raw, auxiliary)
    compare = policy.decisions(raw, auxiliary, gap if eligible["word_match"] else None)
    base = compare["raw"]
    change = case_candidate(raw, auxiliary)
    choices = {k: compare[k] for k in ("raw", "pp6", "gap_once", "letter_match", "letter_no_gap")}
    choices.update(
        case_only=auxiliary if change else base,
        case_gap=auxiliary if change else compare["letter_match"],
        vlm_gap=single(raw, gap), vlm_pad=single(raw, padded),
        gap=compact(gap["pred"]), padded=compact(padded["pred"]),
        upper=base.upper() if policy.letters(base) else base,
        lower=base.lower() if policy.letters(base) else base,
        title=base.capitalize() if policy.letters(base) else base,
    )
    return choices, dict(case_candidates=int(change), match_reads=int(eligible["letter_match"]),
                         case_gap_reads=int(not change and eligible["letter_match"]))


def native(ctx, image):
    return next(ctx.greedy(ctx.prepare([image], "text"), limit=48))


@torch.inference_mode()
def transcribe(ctx, image, method, pp6=None):
    raw = native(ctx, image)
    if method in {"vlm_gap", "vlm_pad"}:
        key = "gap" if method == "vlm_gap" else "padded"
        return single(raw, native(ctx, word_views.word_views(image)[0][key]))
    if method not in {"case_only", "case_gap"} or pp6 is None:
        raise ValueError("Expected a requested case policy and a frozen auxiliary reader")
    auxiliary = compact(pp6.read(image)[0])
    if case_candidate(raw, auxiliary):
        return auxiliary
    if method == "case_only" or not policy.triggers(raw, auxiliary)["letter_match"]:
        return compact(raw["pred"])
    gap = native(ctx, word_views.word_views(image)[0]["gap"])
    return policy.decisions(raw, auxiliary, gap)["letter_match"]


@torch.inference_mode()
def observe(ctx, image, pp6):
    views = word_views.word_views(image)[0]
    if views["gap"].size != views["padded"].size:
        raise ValueError("Different canvas sizes")
    return dict(raw=native(ctx, image), auxiliary=compact(pp6.read(image)[0]),
                gap=native(ctx, views["gap"]), padded=native(ctx, views["padded"]))


def generate(args, cfg, model, inputs, rows):
    stamp = fingerprint(dict(protocol=protocol(cfg, model, args.device), script=digest(__file__),
                             roster=digest(LOCK), pp6=ctc.REVISION))
    ctx = pp6 = None
    outputs = {}
    for i, r in enumerate(rows, 1):
        key = r["sample_id"]
        image = load_image(Path(cfg["bench_root"]), r)
        path = args.output / model / (key + ".json")
        spec = dict(protocol=stamp, sample=key, pixels=r["pixel_sha256"])
        if not path.exists() and not args.cached:
            if ctx is None:
                ctx, pp6 = readers(cfg, model, args.device)
            result = observe(ctx, image, pp6)
            save(path, dict(spec=spec, result=result, digest=fingerprint(result)))
        item = read(path)
        if item["spec"] != spec or item["digest"] != fingerprint(item["result"]):
            raise ValueError("Unexpected reading")
        inputs[str(path)] = digest(path)
        outputs[key] = item["result"]
        if i % 25 == 0 or i == len(rows):
            print(model, i, "of", len(rows), flush=True)
    del ctx, pp6
    gc.collect()
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return outputs


def benchmark(args, cfg):
    path = Path(cfg["bench_root"]) / "word_regions" / (NAME + ".jsonl")
    settings = read(LOCK)
    rows = read_rows(path)
    if (settings["file"] != digest(path) or settings["parent"] != digest(PARENT)
            or len(rows) != settings["n"] or len({r["group_id"] for r in rows}) != settings["groups"]
            or len({r["gt"].lower() for r in rows}) != len(rows)
            or len({r["sample_id"] for r in rows}) != len(rows)):
        raise ValueError("Unexpected control sample")
    files = (args.config, __file__, path, PARENT, LOCK, case_transfer.__file__)
    inputs = {str(p): digest(p) for p in files}
    observed = {m: generate(args, cfg, m, inputs, rows) for m in MODELS}
    results = []
    for model, batch in observed.items():
        predictions = {}
        counts = Counter()
        for k, item in batch.items():
            predictions[k], flags = decisions(**item)
            counts.update(flags)
        for result in case_transfer.compare(rows, predictions):
            results.append(dict(model=model, **(counts if result["form"] == "all" else {}), **result))
    case_transfer.adjust(results, MODELS)
    dest = args.output / "scores.csv"
    print(write_table(results, dest), "comparisons")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/case-transfer"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--method", choices=("case_only", "case_gap", "vlm_gap", "vlm_pad"))
    args = parser.parse_args()
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    if args.image:
        if args.cached or not (args.method and args.model):
            parser.error("Supply --method and --model for a new word")
        if args.method.startswith("vlm_"):
            ctx = context_lines.line_context(config["models"][args.model], config["runtime"], args.device)
            extra = None
        else:
            ctx, extra = readers(config, args.model, args.device)
        with Image.open(args.image) as f:
            text = transcribe(ctx, f.convert("RGB"), args.method, extra)
        print(json.dumps(dict(pred=text), ensure_ascii=False))
    elif args.model or args.method:
        parser.error("Benchmark scores require the full model set")
    else:
        benchmark(args, config)
