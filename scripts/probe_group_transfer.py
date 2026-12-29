#!/usr/bin/env python3
"""Test the preselected KV group on independent prefixes with on-page spelling conflicts."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import gc
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoTokenizer

import probe_cache_groups as search
import probe_cue_routes
from probe_cue_routes import check_plan, measure
import probe_extra_print as printed
import probe_history_recode as frames
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import group_transfer as study
from ocr_mech.report.evidence_tables import MODELS, write_table


def extra(opts, inputs):
    config = Namespace(fonts=opts.fonts, output=opts.root/"print-extra", plan=False)
    for row in printed.prepare(config, inputs):
        rec = row["record"]
        a, b = rec["line"].split("{}")
        c, d = rec["last"].split("{}")
        frame = dict(before=a, bridge=" ".join((b, rec["middle"], c)), tail=d)
        words = dict(O=rec["normal"], X=rec["altered"])
        paths = {u+v: Path(row["paths"][u]["repeat_"+v]) for u in "OX" for v in "OX"}
        yield row["page"], frame, words, paths


def panels(cfg, opts, inputs):
    return dict(blocks=list(frames.blocks(opts, cfg, inputs)), type=list(frames.rendered(opts, inputs)),
                extra=list(extra(opts, inputs)))


def validate_calibration(cfg, opts, model, inputs):
    # Recreate the ranking without running a search on any of the evaluation images.
    config = Namespace(output=opts.root/"cache-groups", device=opts.device, cached=True, plan=False)
    ranked = search.run_model(cfg, config, model, inputs)
    source = config.output/model/"selected.json"
    selected = read(source)["group"]
    if ranked[0]["group"] != selected:
        raise ValueError("Different preselected group")
    return selected, digest(source)


@torch.inference_mode()
def evaluate(ctx, path, plan, selected):
    with Image.open(path) as im:
        batch = ctx.prepare([im.convert("RGB")], "text")
    visual = ctx.visual(batch)
    x, o = search.options(plan)
    options = dict(O=o, X=x)
    readings = {k: [] for k in study.SITES}
    errors = []
    for q in (0, 1):
        prompt, slot, cache, ids = search.prepare(ctx, visual, plan, q)
        groups = search.census(cache)
        assignments = study.treatments(groups, selected)
        for k, (offset, subset) in assignments.items():
            logits = search.checked(ctx, prompt, cache, slot+offset, ids, subset)
            data = measure(logits, options)
            if k == "selected":
                errors.append(search.controls(ctx, prompt, cache, slot, ids, subset, logits))
                anchor = logits[[2, 7]].clone()
            else:
                errors.append(float((anchor-logits[[2, 7]]).abs().max()))
            if k == "all":
                reference = search.base.cross(cache, slot, ids, independent=True)
                full = search.base.readout(ctx, prompt, reference)
                errors.append(float((full-logits).abs().max()))
            readings[k].append(data)
        del cache
    if not all(0 <= e <= .04 for e in errors):
        raise ValueError("Unexpected effect on control logits")
    sibling, = assignments["sibling"][1]
    return dict(slot=slot, options=options, grid=batch["image_grid_thw"][0].tolist(),
                groups=len(groups), sibling=search.study.name(sibling), error=max(errors), tables=readings)


def run_model(cfg, opts, model, roster, inputs):
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    generated = search.study.calibration(tok, cfg["seed"])
    seen = {w for item in generated for w in item["words"].values()}
    if len(seen) != 2*search.study.COUNT:
        raise ValueError("Duplicated calibration words")
    folder = opts.output/model
    if not opts.plan:
        selected, receipt = validate_calibration(cfg, opts, model, inputs)
        modules = (study, probe_cue_routes, printed, frames.transfer, frames.previous, frames.previous.direct)
        code = {str(p): digest(p) for p in [__file__, *(m.__file__ for m in modules)]}
        stamp = dict(code=code, selected=selected, selection=receipt, config=inputs[str(opts.config)])
        settings = folder/"settings.json"
        mark = inputs[str(settings)] = search.freeze(settings, stamp, opts.cached)
        inputs.update(code)
    ctx = None
    for cohort, rows in roster.items():
        specs = []
        for g, frame, words, _ in rows:
            if seen.intersection(words.values()):
                raise ValueError("Calibration overlapped evaluation")
            spec = search.base.token_reuse.design(tok, frame, words, "cue")
            if spec["status"] == "ok":
                check_plan(spec)
            specs.append(dict(group=g, **spec))
        counts = Counter(p["status"] for p in specs)
        expected = {p["group"] for p in specs if p["status"] == "ok"}
        print(model, cohort, counts, len(expected), "words", flush=True)
        if opts.plan:
            continue
        plan_path = folder/cohort/"plan.json"
        inputs[str(plan_path)] = search.freeze(plan_path, specs, opts.cached)
        conditions, records, errors = set(), [], []
        for i, rec in enumerate(specs):
            if rec["status"] != "ok":
                continue
            vals = {}
            plan = dict(rec)
            g = plan.pop("group")
            for case, path in rows[i][-1].items():
                if inputs[str(path)] != digest(path):
                    raise ValueError("Changed evaluation image")
                key = dict(cohort=cohort, group=g, item=i, case=case, plan=frames.fingerprint(plan),
                           image=inputs[str(path)], settings=mark)
                dest = folder/cohort/f"{i:02d}-{case}.json"
                if not opts.cached and not dest.exists() and ctx is None:
                    ctx = line_context(cfg["models"][model], cfg["runtime"], opts.device)
                    if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Expected frozen model")
                result = memo(dest, key, lambda: evaluate(ctx, path, plan, selected), opts, inputs)
                if not 0 <= result["error"] <= .04:
                    raise ValueError("Unexpected reconstruction errors")
                errors.append(result["error"])
                conditions.add((result["sibling"], result["groups"]))
                vals[case] = result["tables"]
            records.append((i, g, vals))
            if not opts.cached:
                print(model, cohort, i+1, "of", len(rows), flush=True)
        (sibling, groups), = conditions
        summary, effects = study.summary(records, model, cohort, selected, expected, cfg["seed"])
        report = dict(model=model, cohort=cohort, selected=selected, sibling=sibling, groups=groups,
                      images=len(errors), assignments=80*len(errors), max_error=max(errors),
                      n=len(rows), eligible=counts["ok"], words=len(expected))
        yield summary, effects, report


def run(opts):
    cfg = load_config(opts.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(opts.config): digest(opts.config)}
    roster = panels(cfg, opts, inputs)
    records, effects, audit = [], [], []
    for m in ([opts.model] if opts.model else MODELS):
        for local, terms, counts in run_model(cfg, opts, m, roster, inputs):
            records.extend(local)
            effects.extend(terms)
            audit.append(counts)
        gc.collect()
    if not opts.plan and not opts.model:
        outputs = {}
        for name, rows in dict(records=records, effects=study.adjust(effects, MODELS), audit=audit).items():
            path = opts.output/(name+".csv")
            print(write_table(rows, path), path)
            outputs[name] = digest(path)
        save(opts.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/group-transfer"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(parser.parse_args())
