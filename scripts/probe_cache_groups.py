#!/usr/bin/env python3
"""Find a shared key/value group from generated strings and a blank canvas only."""

from argparse import ArgumentParser
import gc
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_token_binding as base
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import cache_groups as study
from ocr_mech.report.evidence_tables import MODELS, write_table


def census(cache):
    names = {}
    for j, layer in enumerate(cache.layers):
        if base.routes.recurrent(layer):
            continue
        if layer.keys.ndim != 4 or layer.keys.shape != layer.values.shape or layer.keys.shape[0] != 4:
            raise ValueError("Expected equal-sized dense KV groups")
        for i in range(layer.keys.size(1)):
            names[study.name((j, i))] = (j, i)
    if not names:
        raise ValueError("Missing attention cache")
    return names


def intervene(cache, slot, assignments, selected, *, independent=False):
    """The unselected groups always receive their complete original K, V and all other rows."""
    allowed = set(census(cache).values())
    if not isinstance(selected, (set, frozenset)) or not selected <= allowed:
        raise ValueError("Invalid group subset")
    original = assignments[:, 2:3].expand(-1, 3)
    out = base.cross(cache, slot, assignments if independent else original)
    if independent:
        # Restore the complement in an independently assembled copy.
        selected = allowed - selected
        assignments = original
    for j, i in selected:
        for field, ids in (("keys", assignments[:, 0]), ("values", assignments[:, 1])):
            donor = getattr(cache.layers[j], field)
            dest = getattr(out.layers[j], field)
            dest[:, i, slot, :].copy_(donor[:, i, slot, :].index_select(0, ids))
    return out


def prepare(ctx, visual, spec, q):
    query = spec["queries"][base.token_reuse.CUTS[q]]
    if not query or spec["endings"]["A"] != spec["endings"]["B"]:
        raise ValueError("Invalid matched query")
    prompt = ctx.extend(visual, [spec["histories"][k]+query for k in base.study.STATES])
    last = prompt["inputs_embeds"][:, -1]
    pos = prompt["position_ids"]
    if (not prompt["attention_mask"].all() or not torch.equal(last, last[0:1].expand_as(last))
            or not torch.equal(pos, pos[..., :1, :].expand_as(pos))):
        raise ValueError("Different condition lengths or queries")
    slot = visual[0].size(1)+spec["slot"]
    cache = base.routes.prefix_cache(ctx, prompt)
    base.validate(cache, slot)
    ids = torch.tensor(study.donors(q), device=last.device)
    return prompt, slot, cache, ids


def options(spec):
    a, b = (spec["endings"]["A"][k][0] for k in ("X", "O"))
    if a == b:
        raise ValueError("Missing differential token")
    return a, b


def checked(ctx, prompt, cache, slot, ids, selected):
    logits = base.readout(ctx, prompt, intervene(cache, slot, ids, selected))
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite scores")
    return logits


def controls(ctx, prompt, cache, slot, ids, selected, actual):
    direct = base.readout(ctx, prompt, intervene(cache, slot, ids, selected, independent=True))
    errors = [(direct-actual).abs().max()]
    # Untouched members of the same batch are the O and X endpoints (indices 2 and 7).
    untouched = base.cross(cache, slot, ids[:, 2:3].expand(-1, 3), independent=True)
    standard = base.readout(ctx, prompt, untouched)
    errors.append((actual[[2, 7]]-standard[[2, 7]]).abs().max())
    peak = float(torch.stack(errors).max())
    if not peak <= .04:
        raise ValueError("Independent or unchanged full logits differ")
    return peak


@torch.inference_mode()
def discover(ctx, visual, plan):
    x, o = options(plan)
    effects, errors = {}, []
    for q in (0, 1):
        prompt, slot, cache, ids = prepare(ctx, visual, plan, q)
        for i, (k, address) in enumerate(census(cache).items()):
            direct = checked(ctx, prompt, cache, slot, ids, {address})
            if i == 0:
                errors.append(controls(ctx, prompt, cache, slot, ids, {address}, direct))
            effects.setdefault(k, []).append((direct[:, x]-direct[:, o]).tolist())
        del cache
    return dict(effects=effects, error=max(errors))


def signature(cfg, opts, model):
    modules = (study, base, base.study, base.routes, base.token_reuse, base.frames, base.frames.rules)
    code = {str(p): digest(p) for p in [__file__, *(m.__file__ for m in modules)]}
    return dict(code=code, reader=base.frames.previous.direct.protocol(cfg, model, opts.device),
                shape=list(study.SHAPE), frame=study.FRAME, seed=cfg["seed"])


def freeze(path, data, cached):
    if not path.exists() and not cached:
        save(path, data)
    if read(path) != data:
        raise ValueError(f"Changed conditions at {path}")
    return digest(path)


def run_model(cfg, opts, model, inputs):
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    plans = study.calibration(tok, cfg["seed"])
    folder = opts.output/model
    if opts.plan:
        print(model, len(plans), "independent calibration strings")
        return []
    path = folder/"settings.json"
    settings = signature(cfg, opts, model)
    mark = inputs[str(path)] = freeze(path, settings, opts.cached)
    inputs.update(settings["code"])
    records, ctx = [], None
    for i, row in enumerate(plans):
        identity = dict(settings=mark, **row)
        dest = folder/f"{i:02d}.json"
        if not dest.exists() and not opts.cached and ctx is None:
            ctx = line_context(cfg["models"][model], cfg["runtime"], opts.device)
            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                raise ValueError("Expected frozen weights")
            with torch.inference_mode():
                blank = Image.new("RGB", study.SHAPE, "white")
                visual = ctx.visual(ctx.prepare([blank], "text"))
        result = memo(dest, identity, lambda: discover(ctx, visual, row["plan"]), opts, inputs)
        if not 0 <= result["error"] <= .04:
            raise ValueError("Invalid controls")
        records.append(result)
        if not opts.cached:
            print(model, len(records), "of", len(plans), flush=True)
    ranked = study.ranking(records)
    first = folder/"selected.json"
    inputs[str(first)] = freeze(first, dict(model=model, settings=mark, group=ranked[0]["group"]), opts.cached)
    print(model, ranked[0]["group"], len(ranked), "groups", flush=True)
    return [dict(model=model, rank=i+1, **v) for i, v in enumerate(ranked)]


def run(opts):
    cfg = load_config(opts.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(opts.config): digest(opts.config)}
    out = []
    for model in ([opts.model] if opts.model else MODELS):
        out.extend(run_model(cfg, opts, model, inputs))
        gc.collect()
    if not opts.plan and not opts.model:
        path = opts.output/"ranking.csv"
        print(write_table(out, path), path)
        save(opts.output/"inputs.json", dict(inputs=inputs, ranking=digest(path)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/cache-groups"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", choices=MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    run(parser.parse_args())
