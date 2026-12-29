#!/usr/bin/env python3
"""Recompute a fixed paragraph policy from its decision records and verify it from the pixels."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
from transformers import AutoTokenizer

from benchmark_frozen_mini import fingerprint, protocol
import probe_expanded_words as exhaustive
import probe_ranked_words as ranked
from probe_spaced_blocks import memo
import read_checked as policy
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.word_consensus import revise
from ocr_mech.report.evidence_tables import MODELS


PARENT = policy.expansion.PARENT
METHODS = ("carry", "checked_words", *policy.BUDGETS)


def source(root, args):
    new = root / "ranked-v2/inputs.json"
    earlier = root / "trim-check/scores.inputs.json"
    receipt, trims = read(new), read(earlier)
    if (receipt["driver"] != digest(ranked.__file__) or receipt["device"] != args.device
            or trims["output"] != digest(root / "trim-check/scores.csv")):
        raise ValueError("Changed word evidence")
    inputs = receipt["inputs"].copy()
    for path, code in trims["inputs"].items():
        if inputs.setdefault(path, code) != code:
            raise ValueError("Disagreeing prior evidence")
    if any(digest(k) != v for k, v in inputs.items()):
        raise ValueError("Missing or changed input")
    files = (new, earlier, root / "trim-check/scores.csv", __file__, policy.__file__,
             policy.row_end.__file__, policy.edges.__file__, policy.punctuation.__file__)
    inputs.update({str(f): digest(f) for f in files})
    plan = read(root / "ranked-v2/plan.json")
    if len(plan["images"]) != 876 or len(plan["panels"]["mini"]) != 216:
        raise ValueError("Different paragraph counts")
    result = dict(images=plan["images"], panels=plan["panels"], inputs=inputs)
    dest = args.output / "plan.json"
    if args.plan and not dest.exists():
        save(dest, result)
    if read(dest) != result:
        raise ValueError("New input or code version")
    inputs[str(dest)] = digest(dest)
    return result


def previous(root, model, spec):
    earlier = {}
    for name, panel in spec["panels"].items():
        data = read(root / "distributed" / model / (name+".json"))
        if data.keys() != panel.keys():
            raise ValueError("Mismatched previous decisions")
        for key, item in data.items():
            stamp = item["stamp"]
            if stamp != panel[key] or earlier.setdefault(stamp, item) != item:
                raise ValueError("Different decisions for repeated image")
    outputs = read(root / "ranked-v2" / model / "blocks.json")
    if outputs.keys() != earlier.keys() or earlier.keys() != spec["images"].keys():
        raise ValueError("Missing or extra output")
    for stamp, prior in earlier.items():
        record = outputs[stamp]
        if any(prior["texts"][k] != record["texts"][k] for k in ("baseline", PARENT)):
            raise ValueError("Different source text")
        value = prior["texts"][PARENT]
        if prior["texts"]["two_trim"] == value:
            transfer = dict(pred=value, changes=[])
        else:
            path = root / "trim-check" / model / (stamp+".json")
            if digest(path) != spec["inputs"][str(path)]:
                raise ValueError("Unverified word transfer")
            transfer = read(path)["result"]
            if (transfer["strict"] != value or transfer["original"] != record["texts"]["baseline"]
                    or transfer["trimmed"] != prior["texts"]["two_trim"]):
                raise ValueError("Different original")
        if revise(value, transfer["changes"]) != transfer["pred"]:
            raise ValueError("Transfer alters additional words")
        yield stamp, record, transfer, prior["costs"][PARENT]


def compose(ctx, pixels, item, carry, limit, method):
    """Require every earlier candidate to have a complete, conflict-free decision."""
    old = policy.BUDGETS[method]
    base = item["texts"][PARENT]
    edits = item["edits"][old]
    if item["refused"][old] or item["checks"][old] != item["offered"][old]:
        raise ValueError("Some candidate readings cannot be reused")
    accepted = policy.edges.active(base, item["texts"][old], edits)
    parent = carry["pred"]
    eligible = policy.eligible(parent, edits)
    kept = policy.eligible(parent, accepted)
    if eligible and any(policy.expansion.prior.commit(ctx, s, [], limit) != s
                        for s in (item["texts"]["baseline"], parent)):
        raise ValueError("Earlier round trip differs")
    final = policy.integrate(ctx, pixels, parent, kept, limit)
    if final["refused"]:
        raise ValueError("Rejected replay needs an independent reading")
    return dict(**final, carried=parent, checked_changes=kept, carried_changes=carry["changes"],
                extra_checks=len(eligible), selected=item["selected"][old], words=item["words"],
                auxiliary_calls=item["auxiliary_calls"][old])


def validate(record, direct, original, strict, first, method):
    details = dict(original=original, strict=strict, first_checks=first, method=method, blocked=0)
    if (any(direct[k] != v for k, v in (details | record).items())
            or direct["pp6_forwards"] < direct["auxiliary_calls"]):
        raise ValueError("The image-only result differs from the archived evidence")


def result(source, choices, carry, checks, live):
    """Keep scores for the end guard and the word-only decision separate."""
    texts = dict(baseline=source["texts"]["baseline"], spaced_check=source["texts"][PARENT],
                 carry=carry["pred"], checked_words=choices[policy.PRIMARY]["before_end"])
    data = dict(texts=texts, edits={}, auxiliary_calls={}, checks={}, added={}, verified={},
                first_checks=checks, pp6={})
    for method in METHODS:
        base = policy.PRIMARY if method == "checked_words" else method
        active = method != "carry"
        v = choices.get(base, {})
        if method in choices:
            texts[method] = v["pred"]
        extra = v["checked_changes"] if active else []
        data["edits"][method] = carry["changes"] + extra
        data["auxiliary_calls"][method] = v["auxiliary_calls"] if active else 0
        data["checks"][method] = v["extra_checks"] if active else 0
        data["added"][method] = len(data["edits"][method])
        data["verified"][method] = int(method in live)
        data["pp6"][method] = live[method]["pp6_forwards"] if method in live else None
    return data


@torch.inference_mode()
def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    spec = source(args.root, args)
    inputs = spec["inputs"]
    mini = set(spec["panels"]["mini"].values())
    for model in MODELS:
        folder = args.output / model
        tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
        ctx = SimpleNamespace(tok=tok, encode=lambda s: tok.encode(s, add_special_tokens=False))
        limit = cfg["runtime"]["max_new_tokens"]["text"]
        pending, readers = {}, {}
        version = fingerprint(dict(model=protocol(cfg, model, args.device),
                                   plan=inputs[str(args.output / "plan.json")]))
        for stamp, item, carry, first in previous(args.root, model, spec):
            path = Path(spec["images"][stamp])
            if digest(path) != stamp:
                raise ValueError("Unexpected paragraph image")
            with Image.open(path) as fp:
                pixels = fp.convert("RGB")
            choices = {k: compose(ctx, pixels, item, carry, limit, k) for k in policy.BUDGETS}
            pending[stamp] = item, choices, carry, first
        direct = {s: {} for s in pending}
        for method in policy.BUDGETS:
            stamps = [
                s for s, (item, choices, _, _) in pending.items()
                if (s in mini and method == policy.PRIMARY)
                or choices[method]["pred"] != item["texts"][PARENT]
            ]
            print(model, method, "to verify", len(stamps), flush=True)
            if args.plan:
                continue

            def generate():
                if method not in readers:
                    readers[method] = policy.CheckedReader(
                        deepcopy(cfg), model, "paragraph", args.device, method=method,
                    )
                return readers[method].read(image)

            for i, stamp in enumerate(stamps, 1):
                image = Path(spec["images"][stamp])
                dest = folder / method / (stamp+".json")
                identity = dict(model=version, method=method, image=stamp)
                value = memo(dest, identity, generate, args, inputs)
                item, choices, _, first = pending[stamp]
                validate(choices[method], value, item["texts"]["baseline"],
                         item["texts"][PARENT], first, method)
                direct[stamp][method] = value
                if i % 10 == 0 or i == len(stamps):
                    print(model, method, i, "of", len(stamps), flush=True)
            readers.clear()
            exhaustive.release(args)
        if args.plan:
            continue
        data = {key: result(*values, direct[key]) for key, values in pending.items()}
        path = folder / "blocks.json"
        if not args.cached and not path.exists():
            save(path, data)
        if read(path) != data:
            raise ValueError("Changed combined output")
        inputs[str(path)] = digest(path)
    if not args.plan:
        save(args.output / "inputs.json", dict(inputs=inputs, driver=digest(__file__)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/checked"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())
