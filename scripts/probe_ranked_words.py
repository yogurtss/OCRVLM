#!/usr/bin/env python3
"""Compare matched PP6 word budgets on the same paragraph images and full vocabulary."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path

import torch

from benchmark_frozen_mini import fingerprint
import probe_expanded_words as exhaustive
from probe_printed_blocks import load_image
from probe_spaced_blocks import memo
import read_expanded as policy
import read_ranked as rank
from run_hncd_config import load_config
import score_expanded_words as scoring
from ocr_mech.adapters import context_lines, ctc
from ocr_mech.config import digest, read, save
from ocr_mech.report.evidence_tables import MODELS


def settings(args):
    source = args.root / "expanded"
    path = source / "inputs.json"
    receipt = read(path)
    if (receipt["driver"] != digest(exhaustive.__file__) or receipt["device"] != args.device
            or any(digest(p) != sig for p, sig in receipt["inputs"].items())):
        raise ValueError("Changed exhaustive source or settings")
    ref = read(source / "plan.json")
    inputs = receipt["inputs"].copy()
    for f in (path, __file__, rank.__file__, scoring.__file__):
        inputs[str(f)] = digest(f)
    result = dict(images=ref["images"], panels=ref["panels"], inputs=inputs)
    spec = args.output / "plan.json"
    if not spec.exists() and args.plan and not args.cached:
        save(spec, result)
    if read(spec) != result or len(result["images"]) != 876:
        raise ValueError("Changed selection plan")
    inputs[str(spec)] = digest(spec)
    print(len(result["images"]), "verified images", flush=True)
    return result, ref


def trace(reader, pixels):
    out = []
    for line in rank.locate(reader, pixels):
        for word in line["words"]:
            word.pop("crop")
        out.append(line)
    return out


def join(old, current):
    """Check all PP6 spans, lines and source coordinates before assigning confidences."""
    merged = []
    for prior, line in zip(old, current, strict=True):
        if line["text"] != prior["text"] or line["rect"] != prior["rect"]:
            raise ValueError("Detected lines changed")
        words = []
        for record, scored in zip(prior["words"], line["words"], strict=True):
            if any(record[k] != scored[k] for k in ("box", "line", "span")):
                raise ValueError("Detected word or position changed")
            words.append(dict(record, strength=scored["strength"]))
        merged.append(dict(prior, words=words))
    return merged


def observe(cfg, args, plan, ref):
    base = Namespace(cached=True, device=args.device, output=args.root / "expanded")
    old = exhaustive.auxiliary(cfg, base, ref)
    result = {}
    reader = None

    def generate():
        nonlocal reader
        if reader is None:
            root = cfg["optional_methods"]["evidence_lines"]["root"]
            reader = exhaustive.frozen(ctc.LineCTC(root, args.device))
        return trace(reader, load_image(image))

    for i, (stamp, image) in enumerate(plan["images"].items(), 1):
        path = args.output / "confidence" / (stamp + ".json")
        setup = dict(image=stamp, original=fingerprint(old[stamp]),
                     plan=plan["inputs"][str(args.output / "plan.json")])
        marks = memo(path, setup, generate, args, plan["inputs"])
        result[stamp] = join(old[stamp], marks)
        if i % 100 == 0 or i == len(old):
            print(i, "matches for PP6 word locations", flush=True)
    return result


def combine(original, plans, outcomes):
    raw = original["texts"]["baseline"]
    result = dict(texts={"baseline": raw, policy.PARENT: original["texts"][policy.PARENT]},
                  edits={policy.PARENT: original["edits"]},
                  added={}, refused={}, offered={}, checks={}, verified={},
                  selected={}, auxiliary_calls={}, words=original["words"], strips=original["strips"])
    for name in rank.RANKS:
        plan = plans[name]
        record = outcomes.get(fingerprint(plan["edits"]))
        if record is None:
            if plan["edits"]:
                raise ValueError("Missing word decisions")
            record = policy.verify(None, None, raw, original["texts"][policy.PARENT], [],
                                   0, controls=False)
        decision = record["results"][policy.PRIMARY]
        result["texts"][name] = decision["pred"]
        result["edits"][name] = [*plan["existing"], *plan["edits"]]
        result["added"][name] = decision["added"]
        result["refused"][name] = decision["refused"]
        result["offered"][name] = len(plan["edits"])
        result["checks"][name] = record["checks"]
        result["verified"][name] = 0
        if result["words"] != plan["words"] or result["strips"] != plan["strips"]:
            raise ValueError("Unequal inputs for word budgets")
        for k in ("selected", "auxiliary_calls"):
            result[k][name] = plan[k]
    for k in ("texts", "added", "refused", "checks", "verified"):
        result[k][policy.PRIMARY] = original[k][policy.PRIMARY]
    for k in ("offered", "auxiliary_calls", "edits"):
        result[k][policy.PRIMARY] = original[k]
    result["selected"][policy.PRIMARY] = original["words"]
    if len({result["selected"][name] for name in rank.RANKS[:3]}) != 1:
        raise ValueError("Matched budgets differ")
    return result


def validate(item, output):
    for key in ("auxiliary_calls", "checks", "added", "refused", "selected"):
        if item[key] != output[key][rank.PRIMARY]:
            raise ValueError("Direct word count or verification mismatch")
    if (item["words"] != output["words"] or item["pp6_forwards"] < item["auxiliary_calls"]
            or item["parent"] != output["texts"][policy.PARENT]
            or item["original"] != output["texts"]["baseline"]
            or item["pred"] != output["texts"][rank.PRIMARY]):
        raise ValueError("Direct text or cost differs")


def one_model(cfg, args, model, plan, regions):
    inputs = plan["inputs"]
    original = read(args.root / "expanded" / model / "blocks.json")
    outputs = {}
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    home = args.output / model
    version = dict(plan=inputs[str(args.output / "plan.json")], model=model)
    live = set()
    engine = ctx = None

    def verify():
        nonlocal ctx
        if ctx is None:
            ctx = exhaustive.frozen(context_lines.line_context(
                cfg["models"][model], cfg["runtime"], args.device,
            ))
        return policy.verify(ctx, load_image(image), raw, parent, edits, limit, controls=False)

    def direct():
        nonlocal engine
        if engine is None:
            engine = rank.RankedReader(deepcopy(cfg), model, "paragraph", args.device)
        return engine.read(image)

    for i, (stamp, image) in enumerate(plan["images"].items(), 1):
        full = original[stamp]
        raw, parent = full["texts"]["baseline"], full["texts"][policy.PARENT]
        plans, outcomes = {}, {}
        for name in rank.RANKS:
            info = rank.proposed(raw, parent, regions[stamp], name)
            plans[name] = info
            edits = info["edits"]
            key = fingerprint(edits)
            if not edits or key in outcomes:
                continue
            setup = dict(**version, image=stamp, proposed=key)
            path = home / "words" / (fingerprint(setup) + ".json")
            outcomes[key] = memo(path, setup, verify, args, inputs)
        out = combine(full, plans, outcomes)
        if out["texts"][rank.PRIMARY] != parent:
            live.add(stamp)
        outputs[stamp] = out
        if i % 100 == 0 or i == len(original):
            print(model, i, "images,", len(live), "changed", flush=True)
    del ctx
    exhaustive.release(args)
    for batch in plan["panels"].values():
        for stamp in batch.values():
            out = outputs[stamp]
            if (out["selected"][rank.PRIMARY] < out["words"]
                    and out["texts"][policy.PARENT] == out["texts"][rank.PRIMARY]):
                live.add(stamp)
                break
    for i, stamp in enumerate(sorted(live), 1):
        image = Path(plan["images"][stamp])
        path = home / "direct" / (stamp + ".json")
        record = memo(path, dict(**version, image=stamp), direct, args, inputs)
        validate(record, outputs[stamp])
        outputs[stamp]["verified"][rank.PRIMARY] = 1
        print(model, i, "of", len(live), "direct matches", flush=True)
    del engine
    exhaustive.release(args)
    path = home / "blocks.json"
    if not args.cached and not path.exists():
        save(path, outputs)
    if read(path) != outputs:
        raise ValueError("Changed decisions")
    inputs[str(path)] = digest(path)


@torch.inference_mode()
def run(cfg, args):
    plan, ref = settings(args)
    if args.plan:
        return
    regions = observe(cfg, args, plan, ref)
    exhaustive.release(args)
    for model in MODELS:
        one_model(cfg, args, model, plan, regions)
    save(args.output / "inputs.json", dict(inputs=plan["inputs"], driver=digest(__file__),
                                          device=args.device))


if __name__ == "__main__":
    import sys

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/ranked-v2"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.score:
        scoring.run(args, driver=sys.modules[__name__], methods=rank.METHODS, primary=rank.PRIMARY)
    else:
        cfg = load_config(args.config)
        torch.manual_seed(cfg["seed"])
        run(cfg, args)
