#!/usr/bin/env python3
"""Recoding one earlier spelling with the same visible characters or exactly one different ID."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import gc
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_print_transfer as transfer
import probe_spelling_history as previous
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import history_recode as rules
from ocr_mech.report.evidence_tables import MODELS, write_table


trace = previous.trace
fingerprint = previous.direct.fingerprint


def blocks(args, cfg, inputs):
    parent = args.root/"repeated-spelling"
    samples = previous.repeated.roster(Path(cfg["bench_root"]), parent, True, inputs)
    design = parent/"design.json"
    inputs[str(design)] = digest(design)
    for i, (s, frame) in enumerate(previous.carriers(parent, samples, inputs)):
        if frame is None:
            raise ValueError("Missing earlier history")
        yield i, frame, previous.repeated_spelling.forms(s["span"]), s["paths"]


def rendered(args, inputs):
    opts = Namespace(output=args.root/"print-transfer", fonts=args.fonts, cached=True, model=None, plan=False)
    for s in transfer.roster(opts, inputs):
        row = s["record"]
        before, end = row["line"].split("{}")
        start, after = row["last"].split("{}")
        frame = dict(before=before, bridge=" ".join((end, row["middle"], start)), tail=after)
        words = dict(O=row["normal"], X=row["altered"])
        paths = {a+b: Path(s["paths"][a]["repeat_"+b]) for a in "OX" for b in "OX"}
        yield s["page"], frame, words, paths


def design(tok, frame, words):
    paths = {k: previous.decision(tok, frame["before"]+w+frame["bridge"], words, frame["tail"])
             for k, w in words.items()}
    return dict(forms=words, **rules.match(tok, paths["O"], paths["X"], frame["before"], words))


@torch.inference_mode()
def evaluate(ctx, image, plan):
    batch = ctx.prepare([image], "text")
    visual = ctx.visual(batch)
    histories = plan["cases"]
    scores = {k: trace.margins(ctx, visual, h) for k, h in histories.items()}
    pair = trace.exchanged_words(ctx, visual, histories["X"], histories["M"])
    replies = dict(X=pair["X"], M=pair["T"], to_X=pair["to_X"], to_M=pair["to_T"])
    for k in ("O", "R"):
        if k in histories:
            replies[k] = trace.greedy(ctx, visual, histories[k])
    labels = {s: k for k, s in plan["forms"].items()}
    words = {k: labels.get(d["word"], "?") for k, d in replies.items()}
    if (not plan["changed"] and (scores["O"] != scores["M"] or replies["O"] != replies["M"])):
        raise ValueError("Identical prompts produced different continuations")
    return dict(scores=scores, replies=replies, words=words, grid=batch["image_grid_thw"][0].tolist())


def model_run(args, cfg, groups, model, inputs):
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    cfg_path = args.output/model/"settings.json"
    code = (previous, previous.repeated, previous.repeated_spelling, trace, trace.routes,
            transfer, transfer.study, transfer.study.pair, rules)
    options = dict(code={str(p): digest(p) for p in [__file__, *(m.__file__ for m in code)]},
                   reader=previous.direct.protocol(cfg, model, args.device))
    inputs.update(options["code"])
    if not args.plan:
        if not cfg_path.exists() and not args.cached:
            save(cfg_path, options)
        if read(cfg_path) != options:
            raise ValueError("Different evaluation protocol")
        inputs[str(cfg_path)] = digest(cfg_path)
    ctx = None
    for cohort, records in groups.items():
        measured, counts = [], Counter()
        for j, (group, frame, words, crops) in enumerate(records):
            plan = design(tok, frame, words)
            results = {}
            measured.append((group, plan, results))
            counts[plan["status"]] += 1
            if plan["status"] != "ok":
                continue
            counts.update(changed=plan["changed"], remote=plan["remote"] is not None)
            if args.plan:
                continue
            if set(crops) != set(rules.CASES):
                raise ValueError("Missing image")
            for case, path in crops.items():
                target = args.output/model/cohort/f"{j:02d}-{case}.json"
                if inputs[str(path)] != digest(path):
                    raise ValueError("Changed image")
                key = dict(image=inputs[str(path)], cohort=cohort, group=group, case=case, assignment=j,
                           plan=fingerprint(plan), settings=inputs[str(cfg_path)])
                if not args.cached and not target.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected frozen model")
                    if design(ctx.tok, frame, words) != plan:
                        raise ValueError("Tokenizer mismatch")

                def generate():
                    with Image.open(path) as img:
                        return evaluate(ctx, img.convert("RGB"), plan)

                results[case] = memo(target, key, generate, args, inputs)
            if (j+1) % 5 == 0:
                print(model, cohort, j+1, "of", len(records), flush=True)
        print(model, cohort, counts, flush=True)
        if not args.plan:
            path = args.output/model/(cohort+".json")
            save(path, [dict(group=group, **p) for group, p, _ in measured])
            inputs[str(path)] = digest(path)
            yield rules.summarize(measured, model, cohort, cfg["seed"])


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if not (args.plan or args.cached) and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    inputs = {str(args.config): digest(args.config)}
    samples = dict(blocks=list(blocks(args, cfg, inputs)), type=list(rendered(args, inputs)))
    effects, words, quality = [], [], []
    for model in MODELS:
        for a, b, c in model_run(args, cfg, samples, model, inputs):
            effects.extend(a)
            words.extend(b)
            quality.append(c)
        gc.collect()
        if not (args.plan or args.cached) and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        outputs = {}
        for label, table in dict(effects=rules.adjusted(effects, MODELS), words=words, audit=quality).items():
            target = args.output/(label+".csv")
            print(write_table(table, target), target)
            outputs[label] = digest(target)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/history-recode"))
    cli.add_argument("--fonts", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(cli.parse_args())
