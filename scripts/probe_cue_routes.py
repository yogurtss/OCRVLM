#!/usr/bin/env python3
"""Localize the remote contribution to token matching across two past cues and later state."""

from argparse import ArgumentParser
import gc
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_token_binding as parent
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import cue_routes as study
from ocr_mech.report.evidence_tables import MODELS, write_table


binding = study.binding
frames = parent.frames
routes = parent.routes
CHECK = (0, 31)
ALTERNATE = (5, 26)


def graft(cache, slot, assignment, independent=False):
    """Recombine two prior rows in the same cache. Never write to any original donor."""
    if slot < 2 or assignment.shape != (8, 5):
        raise ValueError("Unexpected query shape")
    out = parent.cross(cache, slot, assignment[:, [0, 1, 4]], independent=independent)
    for old, layer in zip(cache.layers, out.layers, strict=True):
        if routes.recurrent(layer):
            continue
        for field in ("keys", "values"):
            donor, changed = getattr(old, field), getattr(layer, field)
            if independent:
                indices = assignment[:, [3, 2]]
                pos = torch.arange(slot-2, slot, device=indices.device)
                chosen = donor[indices, :, pos, :].transpose(1, 2)
                setattr(layer, field, torch.cat([changed[:, :, :slot-2], chosen, changed[:, :, slot:]], 2))
            else:
                for j in (1, 2):
                    changed[:, :, slot-j].copy_(donor[:, :, slot-j].index_select(0, assignment[:, 1+j]))
    return out


def check_plan(spec):
    def different(a, b, pos):
        return [j-pos for j, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]

    histories, slot = spec["histories"], spec["slot"]
    if (slot < 2 or spec["endings"]["A"] != spec["endings"]["B"]
            or any(not seq for seq in spec["endings"]["A"].values())
            or different(spec["endings"]["A"]["X"], spec["endings"]["A"]["O"], 0) != [0]):
        raise ValueError("Expected one common pair of alternatives")
    for a, b in (("AO", "BO"), ("AX", "BX")):
        if different(histories[a], histories[b], slot) != [-2, -1]:
            raise ValueError("Earlier cue changed outside the two designated tokens")
    for a, b in (("AO", "AX"), ("BO", "BX")):
        if different(histories[a], histories[b], slot) != [0]:
            raise ValueError("Spelling changed outside the designated token")
    x, y = (spec["queries"][k] for k in ("A", "B"))
    if different(x, y, len(x)) != [-2, -1]:
        raise ValueError("Inconsistent current query")


def measure(logits, options):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite readout")
    u, v = options["X"], options["O"]
    top = logits.argmax(1)
    return dict(logit=(logits[:, u]-logits[:, v]).tolist(),
                choice=(((top == u).float()-(top == v).float())/2).tolist(),
                mass=logits.softmax(1)[:, [u, v]].sum(1).tolist())


@torch.inference_mode()
def evaluate(ctx, path, spec, prior):
    check_plan(spec)
    with Image.open(path) as img:
        batch = ctx.prepare([img.convert("RGB")], "text")
    visual = ctx.visual(batch)
    options = {k: seq[0] for k, seq in spec["endings"]["A"].items()}
    slot = visual[0].size(1)+spec["slot"]
    grid = batch["image_grid_thw"][0].tolist()
    if (grid, slot, options) != (prior["grid"], prior["slot"], prior["options"]):
        raise ValueError("Different location or options")
    tables, errors = [], []
    for q, cut in enumerate(study.token_reuse.CUTS):
        ids = [spec["histories"][k]+spec["queries"][cut] for k in binding.STATES]
        prompt = ctx.extend(visual, ids)
        cache = routes.prefix_cache(ctx, prompt)
        if parent.validate(cache, slot) != prior["attention_layers"]:
            raise ValueError("Different attention depth")
        for layer in cache.layers:
            if not routes.recurrent(layer):
                for data in (layer.keys, layer.values):
                    earlier = data[:, :, :slot-2]
                    if not torch.equal(earlier, earlier[:1].expand_as(earlier)):
                        raise ValueError("History before the cue already changed")
        device = prompt["inputs_embeds"].device
        partial = {k: [] for k in binding.MEASURES}
        for mask in CHECK+study.MIXED:
            assignments = torch.tensor([study.donors(q, mask, t) for t in range(8)], device=device)
            logits = parent.readout(ctx, prompt, graft(cache, slot, assignments))
            readout = measure(logits, options)
            if mask in CHECK:
                endpoint = prior["tables"]["slot"][q]
                if any(readout[k] != endpoint[k][0 if mask == 0 else 7] for k in readout):
                    raise ValueError("Stored endpoint was not exactly repeatable")
                continue
            if mask in ALTERNATE:
                alternative = parent.readout(ctx, prompt, graft(cache, slot, assignments, independent=True))
                errors.append(float((logits-alternative).abs().max()))
            for k in readout:
                partial[k].append(readout[k])
        tables.append(partial)
        del cache
    if not max(errors) <= .04:
        raise ValueError("Disagreement between row assignment implementations")
    return dict(grid=grid, slot=slot, error=max(errors), mixed=tables)


def checkpoints(args, files, model, cohort, rows, tokenizer):
    plans = [dict(group=g, **study.token_reuse.design(tokenizer, text, words, "cue"))
             for g, text, words, _ in rows]
    for plan in plans:
        if plan["status"] == "ok":
            check_plan(plan)
    print(model, cohort, sum(p["status"] == "ok" for p in plans), "eligible", flush=True)
    if not args.plan:
        path = args.root/"token-binding"/model/cohort/"plan.json"
        if read(path) != plans:
            raise ValueError("Changed cohort plan")
        files[str(path)] = digest(path)
    return plans


def run_model(args, cfg, model, panels, files):
    base = args.root/"token-binding"/model
    folder = args.output/model
    direct = frames.previous.direct
    runtime = direct.protocol(cfg, model, args.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    if not args.plan:
        source = base/"settings.json"
        original = read(source)
        files[str(source)] = digest(source)
        if runtime != original["reader"] or any(digest(p) != h for p, h in original["scripts"].items()):
            raise ValueError("Different parent environment")
        files.update(original["scripts"])
        deps = (study, parent, binding, study.token_reuse, routes, frames, direct)
        code = {str(p): digest(p) for p in [__file__, *(m.__file__ for m in deps)]}
        stamp = dict(code=code, previous=files[str(source)], runtime=runtime)
        path = folder/"settings.json"
        if not path.exists() and not args.cached:
            save(path, stamp)
        if read(path) != stamp:
            raise ValueError("Changed run conditions")
        files[str(path)] = mark = digest(path)
        files.update(code)
    ctx = None
    for cohort, rows in panels.items():
        plans = checkpoints(args, files, model, cohort, rows, tokenizer)
        if args.plan:
            continue
        cases, errors = [], []
        for j, plan in enumerate(plans):
            if plan["status"] != "ok":
                continue
            group, _, _, paths = rows[j]
            spec = dict(plan)
            if group != spec.pop("group"):
                raise ValueError("Mismatched item")
            items = {}
            for case, p in paths.items():
                key = f"{j:02d}-{case}.json"
                prev = base/cohort/key
                record = read(prev)
                if digest(p) != files[str(p)]:
                    raise ValueError("Changed image")
                identity = dict(settings=files[str(source)], cohort=cohort, item=j, group=group,
                                case=case, image=files[str(p)], plan=frames.fingerprint(spec))
                old = record["result"]
                if record["identity"] != identity or record["digest"] != frames.fingerprint(old):
                    raise ValueError("Changed binding receipt")
                files[str(prev)] = digest(prev)
                dest = folder/cohort/key
                if not dest.exists() and not args.cached and ctx is None:
                    ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                    if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Expected a frozen OCR reader")
                note = dict(settings=mark, previous=files[str(prev)], image=files[str(p)])
                result = memo(dest, note, lambda: evaluate(ctx, p, spec, old), args, files)
                if (not 0 <= result["error"] <= .04 or result["slot"] != old["slot"]
                        or result["grid"] != old["grid"]):
                    raise ValueError("Unexpected readout geometry")
                errors.append(result["error"])
                items[case] = study.evaluate(result, old)
            cases.append((j, group, items))
            print(model, cohort, j+1, "of", len(rows), flush=True)
        records, terms = study.summarize(cases, model, cohort, cfg["seed"])
        audit = dict(model=model, cohort=cohort, images=len(errors), assignments=len(errors)*512,
                     new=len(errors)*384, controls=len(errors)*64, max_error=max(errors))
        yield records, terms, audit


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = {str(args.config): digest(args.config)}
    roster = dict(blocks=list(frames.blocks(args, cfg, files)), type=list(frames.rendered(args, files)))
    records, terms, audit = [], [], []
    for model in ((args.model,) if args.model else MODELS):
        for local, effects, checks in run_model(args, cfg, model, roster, files):
            records.extend(local)
            terms.extend(effects)
            audit.append(checks)
        gc.collect()
    if args.cached:
        out = {}
        for key, rows in dict(records=records, effects=study.adjust(terms, MODELS), audit=audit).items():
            path = args.output/(key+".csv")
            print(write_table(rows, path), path)
            out[key] = digest(path)
        save(args.output/"inputs.json", dict(inputs=files, outputs=out))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/cue-routes"))
    cli.add_argument("--fonts", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--model", choices=MODELS)
    group.add_argument("--cached", action="store_true")
    run(cli.parse_args())
