#!/usr/bin/env python3
"""Reread the later occurrence of a repeated word, using only the image and native transcript."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
import trace_spelling_history as history
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.metrics import repeated_words as rules
from ocr_mech.report.evidence_tables import MODELS
from ocr_mech.tracing import stop_routes as routes


def exclude(data, span, offset):
    """Hide cached positions at the next query, leaving length and all position IDs intact."""
    lo, hi = span
    mask = data["attention_mask"].clone()
    if not 0 <= lo < hi or not 1 <= offset or offset+hi >= mask.shape[-1] or not mask.all():
        raise ValueError("Mask touches prompt, padding or last word query")
    mask[:, offset+lo:offset+hi] = 0
    return {**data, "attention_mask": mask}


def check_mask(ctx, data, cache, span, offset):
    """Replacing the masked K/V entries by extreme values must have no effect on the readout."""
    lo, hi = [offset+i for i in span]
    other = deepcopy(cache)
    layers = 0
    for layer in other.layers:
        if routes.recurrent(layer):
            continue
        layer.keys[:, :, lo:hi].zero_()
        layer.values[:, :, lo:hi].fill_(23.)
        layers += 1
    u = routes.last_logits(ctx, data, deepcopy(cache))
    v = routes.last_logits(ctx, data, other)
    if not layers or not torch.isfinite(u).all() or not torch.equal(u, v):
        raise ValueError("Masked entries affected the next query")
    return layers


def interrogate(ctx, visual, trial, controls):
    base = dict(free=trial["variants"]["retry"], left=trial["left"])
    data = history.query(ctx, visual, base["free"])
    cache = routes.prefix_cache(ctx, data)
    offset = visual[0].size(1)
    detections = {"retry": history.continue_word(ctx, base, data, deepcopy(cache))}
    tested = 0
    for key in ("mask", "remote"):
        if trial[key] is None:
            continue
        masked = exclude(data, trial[key], offset)
        if controls:
            tested += check_mask(ctx, masked, cache, trial[key], offset)
        detections[key] = history.continue_word(ctx, base, masked, deepcopy(cache))
    if controls:
        for key in ("split", "elsewhere"):
            if key in trial["variants"]:
                part = dict(free=trial["variants"][key], left=trial["left"])
                detections[key] = history.greedy(ctx, visual, part)
    return detections, tested


@torch.inference_mode()
def reread(ctx, path, raw, limit=512, *, controls=True):
    plan = rules.plan(ctx.tok, raw, limit)
    if not controls:
        for q in plan["queries"]:
            q["variants"] = {"retry": q["variants"]["retry"]}
    answers, tested = [], 0
    if plan["queries"]:
        with Image.open(path) as im:
            visual = ctx.visual(ctx.prepare([im.convert("RGB")], "text"))
        for item in plan["queries"]:
            response, n = interrogate(ctx, visual, item, controls)
            answers.append(response)
            tested += n
    updates = rules.revise(ctx.tok, raw, plan, answers, limit)
    return dict(plan=plan, answers=answers, masked_layers_tested=tested, **updates)


class RepeatReader:
    def __init__(self, cfg, model, device):
        self.reader = FrozenReader(cfg, model, "paragraph", "baseline", device)
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        decoder = self.reader.decoder
        self.ctx = line_context(cfg["models"][model], cfg["runtime"], device, adapter=decoder.adapter)
        if decoder.line_ctc is not None or self.ctx.model.training:
            raise ValueError("Expected one frozen model")

    @torch.inference_mode()
    def read(self, path):
        reading = self.reader.read(path)
        raw = reading["pred"]
        if reading["pp6_forwards"]:
            raise ValueError("Unexpected auxiliary inference")
        result = reread(self.ctx, path, raw, self.limit, controls=False)
        chosen = result["results"][rules.PRIMARY]
        return dict(original=raw, **chosen, method=rules.PRIMARY, pp6_forwards=0,
                    repeated=result["plan"]["repeated"], queries=len(result["answers"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("images", type=Path, nargs="+")
    opts = cli.parse_args()
    config = load_config(opts.config)
    torch.manual_seed(config["seed"])
    if opts.device.startswith("cuda"):
        torch.cuda.set_device(opts.device)
    engine = RepeatReader(config, opts.model, opts.device)
    for index, path in enumerate(opts.images):
        print(json.dumps(dict(index=index, model=opts.model, **engine.read(path)), ensure_ascii=False), flush=True)
