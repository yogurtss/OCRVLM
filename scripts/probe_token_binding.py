#!/usr/bin/env python3
"""Cross token boundary and spelling separately in the cached keys, values and remainder."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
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
from ocr_mech.metrics import token_binding as study, token_reuse
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import stop_routes as routes


def cross(cache, slot, sources, independent=False):
    """Gather fresh batched cache entries, preserving independent recurrent state per row."""
    if not cache.layers or sources.shape != (8, 3):
        raise ValueError("Expected eight assignments")
    k, v, r = sources.unbind(1)
    out = copy(cache)
    out.layers = []
    for layer in cache.layers:
        result = copy(layer)
        if routes.recurrent(layer):
            for name in ("conv_states", "recurrent_states"):
                states = getattr(layer, name)
                if not states or any(not torch.is_tensor(t) or len(t) != 4 for t in states.values()):
                    raise ValueError("Unexpected aggregate memory shape")
                setattr(result, name, {i: t.index_select(0, r) for i, t in states.items()})
            result.has_previous_state = copy(layer.has_previous_state)
        else:
            for name, index in (("keys", k), ("values", v)):
                tensor = getattr(layer, name)
                if tensor.ndim != 4 or len(tensor) != 4 or not 0 <= slot < tensor.size(2):
                    raise ValueError("Unexpected cache dimensions")
                dest = tensor.index_select(0, r)
                if independent:
                    # A separate full row-wise selection, including intact endpoints.
                    select = torch.arange(tensor.size(2), device=index.device).view(1, 1, -1, 1) == slot
                    dest = torch.where(select, tensor.index_select(0, index), dest)
                else:
                    dest[:, :, slot, :].copy_(tensor[:, :, slot, :].index_select(0, index))
                setattr(result, name, dest)
        out.layers.append(result)
    return out


def validate(cache, slot):
    """For each tokenization, changing the spelling cannot affect any preceding row."""
    peaks = []
    for layer in cache.layers:
        if not routes.recurrent(layer):
            for z in (layer.keys, layer.values):
                if not 2 <= slot < z.shape[2]-1:
                    raise ValueError("Missing token before or after the tested slot")
                peaks.append((z[::2, :, :slot]-z[1::2, :, :slot]).abs().max())
    if not peaks or float(torch.stack(peaks).max()) != 0:
        raise ValueError("Earlier cache already depends on the later spelling")
    return len(peaks)//2


def readout(ctx, prompt, cache):
    data = dict(inputs_embeds=prompt["inputs_embeds"][:1, -1:].expand(8, -1, -1).contiguous(),
                position_ids=prompt["position_ids"][..., :1, -1:].expand(
                    *prompt["position_ids"].shape[:-2], 8, 1).contiguous(),
                attention_mask=prompt["attention_mask"][:1].expand(8, -1).contiguous())
    h = ctx.lm(**data, past_key_values=cache, use_cache=True).last_hidden_state
    return ctx.head(h[:, -1]).float()


def evaluate_slot(ctx, prompt, cache, slot, q, options):
    device = prompt["inputs_embeds"].device
    trials = [(s, t) for s in (0, 7) for t in (0, 7, 3, 4)]
    controls = torch.tensor([study.sources(q, s, t) for s, t in trials], device=device)
    ref = readout(ctx, prompt, cross(cache, slot, controls, independent=True))
    output = {k: [] for k in study.MEASURES}
    u, v = options["X"], options["O"]
    errors = []
    for s in range(8):
        assignments = torch.tensor([study.sources(q, s, t) for t in range(8)], device=device)
        logits = readout(ctx, prompt, cross(cache, slot, assignments))
        for j, (x, t) in enumerate(trials):
            if s == x:
                errors.append((ref[j]-logits[t]).abs().max())
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid readout")
        top = logits.argmax(1)
        output["logit"].append((logits[:, u]-logits[:, v]).tolist())
        output["choice"].append((((top == u).float()-(top == v).float())/2).tolist())
        output["mass"].append(logits.softmax(1)[:, [u, v]].sum(1).tolist())
    peak = float(torch.stack(errors).max())
    if peak > .04:
        raise ValueError("Self or paired row exchange changed logits")
    return output, peak


@torch.inference_mode()
def evaluate(ctx, path, plan):
    with Image.open(path) as img:
        batch = ctx.prepare([img.convert("RGB")], "text")
    visual = ctx.visual(batch)
    if plan["endings"]["A"] != plan["endings"]["B"] or plan["queries"]["A"] == plan["queries"]["B"]:
        raise ValueError("Expected a cue intervention")
    options = {k: seq[0] for k, seq in plan["endings"]["A"].items()}
    if options["X"] == options["O"]:
        raise ValueError("Missing token contrast")
    slot = visual[0].size(1)+plan["slot"]
    tables = {k: [] for k in study.SITES}
    errors, depths = [], set()
    for q, name in enumerate(token_reuse.CUTS):
        prefix = plan["queries"][name]
        ids = [plan["histories"][k]+prefix for k in study.STATES]
        prompt = ctx.extend(visual, ids)
        pos = prompt["position_ids"]
        last = prompt["inputs_embeds"][:, -1]
        if (not torch.equal(last, last[:1].expand_as(last)) or not prompt["attention_mask"].all()
                or not torch.equal(pos, pos[..., :1, :].expand_as(pos))):
            raise ValueError("Different queries or lengths")
        cache = routes.prefix_cache(ctx, prompt)
        depths.add(validate(cache, slot))
        for i, label in enumerate(study.SITES):
            output, peak = evaluate_slot(ctx, prompt, cache, slot+i, q, options)
            tables[label].append(output)
            errors.append(peak)
        del cache
    depth, = depths
    return dict(grid=batch["image_grid_thw"][0].tolist(), error=max(errors), attention_layers=depth,
                slot=slot, options=options, tables=tables)


def run_model(cfg, args, model, roster, inputs):
    folder = args.output/model
    settings = folder/"settings.json"
    prior = frames.previous
    modules = (study, token_reuse, routes, frames, frames.rules, frames.trace, prior, prior.repeated,
               prior.repeated_spelling, prior.direct, frames.transfer, frames.transfer.study, frames.transfer.study.pair)
    code = {str(p): digest(p) for p in [__file__, *(m.__file__ for m in modules)]}
    stamp = dict(scripts=code, reader=prior.direct.protocol(cfg, model, args.device))
    if not args.plan:
        if not settings.exists() and not args.cached:
            save(settings, stamp)
        if read(settings) != stamp:
            raise ValueError("Different runtime")
        inputs[str(settings)] = digest(settings)
        inputs.update(code)
    tokenizer = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    ctx = None
    for cohort, rows in roster.items():
        data, counts, errors = [], Counter(), []
        depths = set()
        for j, (group, frame, words, paths) in enumerate(rows):
            spec = token_reuse.design(tokenizer, frame, words, "cue")
            images = {}
            data.append((group, spec, images))
            counts[spec["status"]] += 1
            if args.plan or spec["status"] != "ok":
                continue
            for case, path in paths.items():
                if inputs[str(path)] != digest(path):
                    raise ValueError("Changed image")
                dest = folder/cohort/f"{j:02d}-{case}.json"
                identity = dict(settings=inputs[str(settings)], cohort=cohort, group=group,
                                item=j, case=case, image=inputs[str(path)], plan=frames.fingerprint(spec))
                if not args.cached and not dest.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                            raise ValueError("Expected frozen model")
                    if token_reuse.design(ctx.tok, frame, words, "cue") != spec:
                        raise ValueError("Tokenizer changed")

                def measure():
                    return evaluate(ctx, path, spec)

                value = images[case] = memo(dest, identity, measure, args, inputs)
                if not 0 <= value["error"] <= .04:
                    raise ValueError("Excessive cache reconstruction error")
                errors.append(value["error"])
                depths.add(value["attention_layers"])
            print(model, cohort, j+1, "of", len(rows), flush=True)
        print(model, cohort, counts, flush=True)
        if not args.plan:
            path = folder/cohort/"plan.json"
            save(path, [dict(group=k, **v) for k, v, _ in data])
            inputs[str(path)] = digest(path)
            results = study.summary(data, cohort, model, cfg["seed"])
            depth, = depths
            details = dict(model=model, cohort=cohort, n=len(rows),
                           **{k: counts[k] for k in ("ok", "unsplittable", "boundary", "short", "long")},
                           images=len(errors), assignments=len(errors)*256, controls=len(errors)*32,
                           attention_layers=depth, max_error=max(errors))
            yield results[0], results[1], details


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(args.config): digest(args.config)}
    roster = dict(blocks=list(frames.blocks(args, cfg, inputs)), type=list(frames.rendered(args, inputs)))
    effects, records, audit = [], [], []
    for model in MODELS:
        for summaries, readings, details in run_model(cfg, args, model, roster, inputs):
            effects.extend(summaries)
            records.extend(readings)
            audit.append(details)
        gc.collect()
        if not (args.plan or args.cached) and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        outputs = {}
        for k, rows in dict(effects=study.adjust(effects, MODELS), records=records, audit=audit).items():
            path = args.output/(k+".csv")
            print(write_table(rows, path), path)
            outputs[k] = digest(path)
        save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/token-binding"))
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(parser.parse_args())
