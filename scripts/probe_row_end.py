#!/usr/bin/env python3
"""Separate preceding marks in the image from already decoded marks in a list."""

from argparse import ArgumentParser
from collections import Counter
import gc
from hashlib import sha256
from pathlib import Path

from PIL import ImageFont
import torch

from benchmark_frozen_mini import fingerprint, protocol
import row_end
import row_end_material as material
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import row_completion as metrics
from ocr_mech.metrics.behavior import distance
from ocr_mech.report.evidence_tables import MODELS, write_table


PIN = Path("configs/datasets/row_end.lock.json")
ARMS = ("raw", "text_only", "guard")


def histories(ctx, labels):
    """Deliberately encode segments separately. Moving a suffix preserves every token ID."""
    def encode(s):
        ids = ctx.encode(s)
        if (ctx.tok.decode(ids, skip_special_tokens=True) != s
                or not ids or any(i in ctx.eos for i in ids)):
            raise ValueError("History is not exactly encodable")
        return ids

    numbers = {k: encode(v) for k, v in material.DIGITS.items()}
    if any(len(v) != 1 for v in numbers.values()):
        raise ValueError("Expected single-token numbers")
    digits = {k: v[0] for k, v in numbers.items()}
    dots, newline = encode("....."), encode("\n")
    prefixes = {}
    for k in ("none", "five", "seven", "front"):
        num = "five" if k == "front" else k
        suffix = [] if num == "none" else dots+numbers[num]
        mark = "" if num == "none" else "....."+material.DIGITS[num]
        parts, expected = [], []
        for word in labels[:-1]:
            current = encode(word)
            parts.extend((suffix+current if k == "front" else current+suffix)+newline)
            expected.append(mark+word if k == "front" else word+mark)
        parts.extend(encode(labels[-1]))
        expected.append(labels[-1])
        if ctx.tok.decode(parts, skip_special_tokens=True) != "\n".join(expected):
            raise ValueError("Different concatenated history")
        prefixes[k] = parts
    if (sorted(prefixes["five"]) != sorted(prefixes["front"])
            or len(prefixes["five"]) != len(prefixes["seven"])):
        raise ValueError("Unmatched prefix")
    return prefixes, dots, digits


def score(ctx, visual, tokens):
    hidden = ctx.lm(**ctx.extend(visual, [tokens]), use_cache=False).last_hidden_state[:, -1:]
    result = ctx.head(hidden)[0, -1].float()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite answer logits")
    return result


def query(ctx, batch, prefixes, dots, digits):
    """Each branch starts from identical visual embeddings and its model's original positions."""
    visual = ctx.visual(batch)
    out = {}
    for name, prefix in prefixes.items():
        v = score(ctx, visual, prefix)
        mask = torch.zeros_like(v, dtype=torch.bool)
        mask[sorted(i for i in ctx.eos if i is not None)] = True
        if not mask.any() or mask.all():
            raise ValueError("Missing end-of-text IDs")
        odds = v[~mask].logsumexp(0)-v[mask].logsumexp(0)
        d = score(ctx, visual, prefix+dots)
        contrast = d[digits["five"]]-d[digits["seven"]]
        out[name] = dict(continue_log_odds=float(odds), top_eos=bool(mask[v.argmax()]),
                         five_over_seven=float(contrast), tokens=len(prefix))
    return out


def answers(ctx, image):
    batch = ctx.prepare([image], "text")
    raw = next(ctx.greedy(batch, limit=192))
    corrected = row_end.protect(image, raw["pred"])
    return dict(raw=raw["pred"], guard=corrected["pred"], text_only=corrected["text_only"],
                ids=raw["ids"], truncated=raw["truncated"]), batch


def measure(ctx, info, views):
    prefixes, dots, digits = histories(ctx, info["labels"])
    result, logits = {}, {}
    for name, image in views.items():
        result[name], batch = answers(ctx, image)
        logits[name] = query(ctx, batch, prefixes, dots, digits)
    return dict(readings=result, logits=logits)


def pixel_key(im):
    return fingerprint([im.mode, im.size, sha256(im.tobytes()).hexdigest()])


def make(args, cfg):
    items, fonts = {}, {"en": args.en, "zh": args.zh}
    files = {lang: digest(ImageFont.truetype(name, 20).path) for lang, name in fonts.items()}
    for lang, face in fonts.items():
        for i in range(16):
            info, views = material.synthetic(lang, i, face)
            original = views["five"]
            y, w, h = info["top"], *original.size
            below, above = (0, y, w, h), (0, 0, w, y)
            if (len({pixel_key(views[k].crop(below)) for k in material.VIEWS[:4]}) != 1
                    or len({pixel_key(views[k].crop(above))
                            for k in ("five", "match", "conflict")}) != 1):
                raise ValueError("Target or context moved")
            items[f"{lang}_{i:02d}"] = info, views
    examples = {k: (text, views) for k, text, views in material.published(cfg["bench_root"])}
    inputs = {k: [info, {v: pixel_key(im) for v, im in views.items()}]
              for k, (info, views) in (items | examples).items()}
    pin = dict(n=len(items), examples=len(examples), fonts=files, inputs=fingerprint(inputs))
    if args.freeze:
        if PIN.exists():
            raise FileExistsError(PIN)
        save(PIN, pin)
    if read(PIN) != pin:
        raise ValueError("Unexpected images or fonts")
    print(pin, flush=True)
    return items, examples


def summarize(items, data):
    for key, (info, _) in items.items():
        readings = data[key]
        free = {}
        anchor = info["labels"][-1][-3:-1]
        for name in material.VIEWS:
            truth = {"match": "5", "conflict": "7"}.get(name, "")
            v = readings["readings"][name]
            free[name] = {k: metrics.outcome(v[k], anchor, truth) for k in ARMS}
            for k in ARMS:
                free[name][k].update(changed=int(v["raw"] != v[k]),
                                     truncated=int(v["truncated"]))
        yield dict(language=info["language"], free=free, logits=readings["logits"])


def tabulate(model, trials):
    for scope in ("all", "en", "zh"):
        selected = [v for v in trials if scope in ("all", v["language"])]
        for view in material.VIEWS:
            for mode in ARMS:
                counts = Counter()
                for record in selected:
                    counts.update(record["free"][view][mode])
                yield dict(model=model, language=scope, view=view, method=mode,
                           n=len(selected), **counts)


def checks(model, examples, data):
    for key, (gt, views) in examples.items():
        truth = row_end.TAIL.search(gt)
        expected = truth[0].strip()[-1] if truth else ""
        for view in views:
            row = data[key][view]
            for method in ARMS:
                pred = row[method]
                match = row_end.TAIL.search(pred.rstrip())
                value = match[0].strip()[-1] if match else ""
                yield dict(
                    model=model, region=key, view=view, method=method, expected=expected,
                    rating=value, changed=int(row["raw"] != pred), edited=distance(row["raw"], pred),
                    at_limit=int(row["truncated"]), raw_edits=distance(gt, pred),
                )


@torch.inference_mode()
def run(args, cfg, items, examples):
    files = (PIN, __file__, row_end.__file__, material.__file__, metrics.__file__, args.config)
    inputs = {str(p): digest(p) for p in files}
    free, effects, original = [], [], []
    for model in MODELS:
        spec = dict(run=protocol(cfg, model, args.device), inputs={str(p): inputs[str(p)] for p in files})
        ident = fingerprint(spec)
        ctx, records = None, {}
        for i, (key, (info, views)) in enumerate((items | examples).items(), 1):
            dest = args.output / model / (key+".json")
            token = dict(spec=ident, key=key)
            if not args.cached and not dest.exists():
                if ctx is None:
                    ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                    if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                        raise ValueError("Frozen inference only")
                if key in items:
                    response = measure(ctx, info, views)
                else:
                    response = {n: answers(ctx, im)[0] for n, im in views.items()}
                save(dest, dict(info=token, result=response))
            receipt = read(dest)
            if receipt["info"] != token:
                raise ValueError(f"Different trial at {dest}")
            records[key] = receipt["result"]
            inputs[str(dest)] = digest(dest)
            if i % 4 == 0 or i == 1:
                print(model, i, "of", len(items)+len(examples), flush=True)
        del ctx
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()
        trials = list(summarize(items, records))
        free.extend(tabulate(model, trials))
        effects.extend(metrics.summary(model, trials, cfg["seed"]))
        original.extend(checks(model, examples, records))
    metrics.adjust(effects)
    files = {}
    for name, table in [("free", free), ("effects", effects), ("published", original)]:
        path = args.output / (name+".csv")
        print(write_table(table, path), name)
        files[str(path)] = digest(path)
    save(args.output / "inputs.json", dict(inputs=inputs, outputs=files))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/row-end"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--en", default="DejaVuSans.ttf")
    cli.add_argument("--zh", default="/mnt/c/Windows/Fonts/simsun.ttc")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--plan", action="store_true")
    action.add_argument("--cached", action="store_true")
    args = cli.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    trials, observations = make(args, cfg)
    if not args.plan and not args.freeze:
        run(args, cfg, trials, observations)
