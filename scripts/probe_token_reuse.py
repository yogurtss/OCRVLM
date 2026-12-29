#!/usr/bin/env python3
"""Hold spelling and position fixed. Change the ID at the decision or the one before it."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy, deepcopy
import gc
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_history_recode as frames
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import token_reuse as study
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import stop_routes as routes


def transplant(source, dest, slot, part):
    """One row in the full-attention caches only. Keep the receiver's recurrent state."""
    if part not in study.INTERVENTIONS:
        raise ValueError("Unknown exchange")
    index = slot+int(part == "next")
    out = copy(dest)
    # Copy layers separately so even a shared storage view cannot carry a row edit to another layer.
    out.layers = [deepcopy(layer) for layer in dest.layers]
    for donor, receiver in zip(source.layers, out.layers, strict=True):
        if routes.recurrent(donor) != routes.recurrent(receiver):
            raise ValueError("Different layer types")
        if routes.recurrent(receiver):
            continue
        attrs = ("keys", "values") if part in ("pair", "next") else (part+"s",)
        for name in attrs:
            src, dst = getattr(donor, name), getattr(receiver, name)
            if src.ndim != 4 or src.shape != dst.shape or src.shape[0] != 1 or not 0 <= index < src.size(-2):
                raise ValueError("Expected equal unpadded caches")
            dst[:, :, index].copy_(src[:, :, index])
    return out


def record(logits, options):
    if set(options) != {"O", "X"} or options["O"] == options["X"] or logits.ndim != 1:
        raise ValueError("Invalid readout")
    winner = int(logits.argmax())
    scores = {h: float(logits[k]) for h, k in options.items()}
    probs = logits.softmax(dim=-1)
    return dict(logits=scores, top=winner, maximum=float(logits[winner]),
                winner=next((h for h, v in options.items() if v == winner), "?"),
                mass=sum(float(probs[i]) for i in options.values()))


def probe(ctx, visual, plan, sender, query):
    z = [plan["histories"][sender+h]+query for h in ("X", "O")]
    args, x, o, sites, limit = frames.trace.endpoints(ctx, visual, *z)
    slot = visual[0].size(1)+plan["slot"]
    if (sites == 1).nonzero().flatten().tolist() != [slot] or slot+1 >= sites.numel():
        raise ValueError("Wrong first mention or no subsequent cached position")

    def measure(cache):
        logits = routes.last_logits(ctx, args, cache)
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid logits")
        return logits

    references = {k: measure(deepcopy(v)) for k, v in (("X", x), ("O", o))}
    errors = []
    changed = {}
    for key, donor, receiver in (("X", o, x), ("O", x, o)):
        for part in study.INTERVENTIONS:
            changed[key+part] = measure(transplant(donor, receiver, slot, part))
        own = measure(transplant(receiver, receiver, slot, "pair"))
        errors.append(float((references[key]-own).abs().max()))
        direct = measure(routes.exchange(x, o, sites, 1 if key == "O" else limit-2))
        errors.append(float((direct-changed[key+"pair"]).abs().max()))
        extreme = measure(routes.exchange(x, o, sites, 0 if key == "O" else limit-1))
        errors.append(float((extreme-references[key]).abs().max()))
    if max(errors) > .04:
        raise ValueError("Empty, complete, or independent row exchange disagreement")
    return {**references, **changed}, max(errors)


@torch.inference_mode()
def evaluate(ctx, path, plan):
    with Image.open(path) as img:
        batch = ctx.prepare([img.convert("RGB")], "text")
    visual = ctx.visual(batch)
    out, checks = {}, []
    for sender in study.CUTS:
        responses = {}
        for readout in study.CUTS:
            prefix = plan["queries"][readout]
            key = tuple(prefix)
            if key not in responses:
                data, error = probe(ctx, visual, plan, sender, prefix)
                responses[key] = data
                checks.append(error)
            options = {h: t[0] for h, t in plan["endings"][readout].items()}
            out[sender+readout] = {h: record(scores, options) for h, scores in responses[key].items()}
    return dict(grid=batch["image_grid_thw"][0].tolist(), error=max(checks),
                decisions=len(checks), responses=out)


def run_model(cfg, opts, model, roster, inputs):
    folder = opts.output/model
    settings = folder/"settings.json"
    prior, transfer = frames.previous, frames.transfer
    modules = (study, frames, frames.rules, frames.trace, prior, prior.repeated, prior.repeated_spelling,
               prior.direct, transfer, transfer.study, transfer.study.pair)
    code = {str(p): digest(p) for p in [__file__, *(m.__file__ for m in modules)]}
    stamp = dict(scripts=code, reader=prior.direct.protocol(cfg, model, opts.device))
    if not opts.plan:
        if not settings.exists() and not opts.cached:
            save(settings, stamp)
        if read(settings) != stamp:
            raise ValueError("Different runtime")
        inputs[str(settings)] = digest(settings)
        inputs.update(code)
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    ctx = None
    for cohort, rows in roster.items():
        for factor in study.FACTORS:
            data = []
            counts = Counter()
            totals = Counter()
            errors = []
            for j, (group, frame, words, paths) in enumerate(rows):
                spec = study.design(tok, frame, words, factor)
                images = {}
                data.append((group, spec, images))
                counts[spec["status"]] += 1
                if opts.plan or spec["status"] != "ok":
                    continue
                for case, path in paths.items():
                    if inputs[str(path)] != digest(path):
                        raise ValueError("Changed pixels")
                    dest = folder/cohort/factor/f"{j:02d}-{case}.json"
                    identity = dict(settings=inputs[str(settings)], cohort=cohort, factor=factor, group=group,
                                    item=j, case=case, image=inputs[str(path)], plan=frames.fingerprint(spec))
                    if not opts.cached and not dest.exists():
                        if ctx is None:
                            ctx = line_context(cfg["models"][model], cfg["runtime"], opts.device)
                            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                                raise ValueError("Expected frozen model")
                        if study.design(ctx.tok, frame, words, factor) != spec:
                            raise ValueError("Tokenizer changed")

                    def measure():
                        return evaluate(ctx, path, spec)

                    y = images[case] = memo(dest, identity, measure, opts, inputs)
                    if y["decisions"] != (2 if factor == "target" else 4):
                        raise ValueError("Unanticipated query changes")
                    totals.update(images=1, decisions=y["decisions"])
                    errors.append(y["error"])
                if (j+1) % 4 == 0:
                    print(model, cohort, factor, j+1, "of", len(rows), flush=True)
            print(model, cohort, factor, counts, flush=True)
            if not opts.plan:
                plan = folder/cohort/(factor+".json")
                save(plan, [dict(group=k, **v) for k, v, _ in data])
                inputs[str(plan)] = digest(plan)
                results = study.summary(data, cohort, factor, model, cfg["seed"])
                details = dict(model=model, cohort=cohort, factor=factor, n=len(rows),
                               **{k: counts[k] for k in ("ok", "unsplittable", "boundary", "short", "long")},
                               **totals, max_error=max(errors))
                yield results[0], results[1], details


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(args.config): digest(args.config)}
    roster = dict(blocks=list(frames.blocks(args, cfg, inputs)), type=list(frames.rendered(args, inputs)))
    effects, cells, audit = [], [], []
    for model in MODELS:
        for summaries, readings, details in run_model(cfg, args, model, roster, inputs):
            effects.extend(summaries)
            cells.extend(readings)
            audit.append(details)
        gc.collect()
        if not (args.plan or args.cached) and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        outputs = {}
        for k, rows in dict(effects=study.adjusted(effects, MODELS), cells=cells, audit=audit).items():
            path = args.output/(k+".csv")
            print(write_table(rows, path), path)
            outputs[k] = digest(path)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/token-reuse"))
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(parser.parse_args())
