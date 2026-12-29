#!/usr/bin/env python3
"""Run additional paragraph candidates, sharing PP6 readings across models and repeated inputs."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
import gc
from pathlib import Path

import torch

from benchmark_frozen_mini import fingerprint, protocol
import probe_distributed as old
import probe_printed_blocks as printed
import read_expanded as policy
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.adapters import context_lines, ctc
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import printed_words
from ocr_mech.report.evidence_tables import MODELS


PANELS = dict(mini=216, archive=396, paired_text=96, natural_text=88, small_text=88,
              public_dev=12, public_test=72, screen_check=12, screen_repeat=16, sibling_blocks=103)


def inherited(cfg, args, inputs):
    source = args.root / "printed-results.inputs.json"
    inputs[str(source)] = digest(source)
    earlier = read(source)
    records = {}
    base = Namespace(root=args.root / "printed")
    for suite in ("mini", "virgin", "virgin_v2"):
        for row in printed.rows_for(cfg, suite):
            file = printed.entry_path(base, suite, row, "pp6")
            inputs[str(file)] = digest(file)
            if inputs[str(file)] != earlier[str(file)]:
                raise ValueError("Historical PP6 block changed")
            path = Path(cfg["bench_root"]) / row["image"]
            printed.checked(file, printed.protocol(args, path))
            key = digest(path)
            if key in records:
                raise ValueError("Repeated PP6 source")
            records[key] = str(file)
    if len(records) != 372:
        raise ValueError("Unexpected number of previously read images")
    return records


def roster(cfg, args, inputs):
    receipt = args.root / "distributed/inputs.json"
    inputs[str(receipt)] = digest(receipt)
    meta = read(receipt)
    if meta["driver"] != digest(old.__file__) or meta["device"] != args.device:
        raise ValueError("Different parent study or device")

    def checked(path):
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != meta["inputs"][str(path)]:
            raise ValueError(f"Parent input changed at {path}")
        return path

    checked(args.config)
    bench = Path(cfg["bench_root"])
    images, panels, parents = {}, {}, {m: {} for m in MODELS}
    for group, count in PANELS.items():
        rows = manifests(args.root, bench, group, checked)
        keys = {r["sample_id"] for r in rows}
        if len(keys) != count or len(rows) != count:
            raise ValueError("Incomplete panel")
        batch = {}
        for row in rows:
            k = row["sample_id"]
            file = checked(bench / row["image"])
            stamp = inputs[str(file)]
            images.setdefault(stamp, str(file))
            batch[k] = stamp
        panels[group] = batch
        for model in MODELS:
            source = checked(args.root / "distributed" / model / (group + ".json"))
            data = read(source)
            if data.keys() != keys:
                raise ValueError("Previous paragraph ID mismatch")
            for k, item in data.items():
                stamp = batch[k]
                pair = {name: item["texts"][name] for name in ("baseline", policy.PARENT)}
                if item["stamp"] != stamp or parents[model].setdefault(stamp, pair) != pair:
                    raise ValueError("Repeated images need identical previous decisions")
    if len(images) != 876:
        raise ValueError("Missing or repeated image content")
    return images, panels, parents


def settings(cfg, args):
    inputs = {str(k): digest(k) for k in
              (__file__, policy.__file__, old.__file__, old.prior.__file__, printed.__file__)}
    images, panels, parents = roster(cfg, args, inputs)
    saved = inherited(cfg, args, inputs)
    if not saved.keys() <= images.keys():
        raise ValueError("Previously read image not found")
    versions = {m: fingerprint(protocol(cfg, m, args.device)) for m in MODELS}
    plan = dict(inputs=inputs, images=images, panels=panels, previous=saved, models=versions)
    path = args.output / "plan.json"
    if args.plan and not args.cached and not path.exists():
        save(path, plan)
    if read(path) != plan:
        raise ValueError("Changed images or protocol")
    inputs[str(path)] = digest(path)
    print(len(images), "unique,", len(saved), "existing PP6 reads,", len(images) - len(saved),
          "additional images", flush=True)
    return plan, parents


def frozen(reader):
    if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
        raise ValueError("Expected frozen inference")
    return reader


def release(args):
    gc.collect()
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def auxiliary(cfg, args, plan):
    reader = None

    def generate():
        nonlocal reader
        if reader is None:
            root = cfg["optional_methods"]["evidence_lines"]["root"]
            reader = frozen(ctc.LineCTC(root, args.device))
        return list(printed_words.detected_words(reader, printed.load_image(image)))

    result = {}
    for i, (stamp, file) in enumerate(plan["images"].items(), 1):
        image = Path(file)
        spec = printed.protocol(args, image)
        if stamp in plan["previous"]:
            result[stamp] = printed.checked(Path(plan["previous"][stamp]), spec)
        else:
            dest = args.output / "pp6" / (stamp + ".json")
            result[stamp] = old.prior.memo(dest, spec, generate, args, plan["inputs"])
        if i % 50 == 0 or i == len(plan["images"]):
            print(i, "images with PP6 word reads", flush=True)
    return result


def checked_outputs(item, parent, expected):
    if ((item["original"], item["parent"]) != (parent["baseline"], parent[policy.PARENT])
            or item["checks"] != expected["checks"][policy.PRIMARY]
            or item["auxiliary_calls"] != expected["auxiliary_calls"]
            or item["pred"] != expected["texts"][policy.PRIMARY]
            or item["added"] != expected["added"][policy.PRIMARY]
            or item["refused"] != expected["refused"][policy.PRIMARY]
            or item["pp6_forwards"] < item["auxiliary_calls"]):
        raise ValueError("Image-only inference differs")


def combine(texts, details, result):
    decisions = result["results"]
    if decisions.keys() != set(policy.METHODS):
        raise ValueError("Incomplete verification rules")
    checks = dict.fromkeys(policy.METHODS, result["checks"])
    checks.update(two_votes=0, three_votes=0)
    if result["reads"]:
        for edit, rec in zip(details["edits"], result["reads"], strict=True):
            if rec and not policy.accepts(policy.PRIMARY, edit, rec):
                checks["either_gap"] += 1
    return dict(
        texts=dict(texts, **{k: v["pred"] for k, v in decisions.items()}),
        edits=[*details["existing"], *details["edits"]],
        added={k: v["added"] for k, v in decisions.items()},
        refused={k: v["refused"] for k, v in decisions.items()},
        offered=len(details["edits"]), checks=checks, words=details["words"],
        strips=details["strips"], auxiliary_calls=details["auxiliary_calls"],
    )


def predict(cfg, args, plan, parents, regions, model):
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    home = args.output / model
    inputs = plan["inputs"]
    version = fingerprint([inputs[str(args.output / "plan.json")], plan["models"][model]])
    outputs, direct = {}, set()
    ctx = engine = None

    def generate():
        nonlocal ctx
        if ctx is None:
            ctx = frozen(context_lines.line_context(cfg["models"][model], cfg["runtime"],
                                                     args.device))
        return policy.verify(ctx, printed.load_image(image), raw, parent, info["edits"], limit,
                             controls=True)

    def transcribe():
        nonlocal engine
        if engine is None:
            engine = policy.ExpandedReader(deepcopy(cfg), model, "paragraph", args.device)
        return engine.read(image)

    for i, (stamp, item) in enumerate(parents.items(), 1):
        image = Path(plan["images"][stamp])
        raw, parent = item["baseline"], item[policy.PARENT]
        info = policy.prepare(raw, parent, regions[stamp])
        if info["edits"]:
            spec = dict(protocol=version, image=stamp, parent=fingerprint(item),
                        proposed=fingerprint(info))
            record = old.prior.memo(home / "words" / (stamp + ".json"), spec, generate, args, inputs)
        else:
            record = policy.verify(None, None, raw, parent, [], limit, controls=True)
        out = combine(item, info, record)
        outputs[stamp] = out
        if out["texts"][policy.PRIMARY] != parent:
            direct.add(stamp)
        if i % 100 == 0 or i == len(parents):
            print(model, i, "images,", len(direct), "changed blocks", flush=True)
    del ctx
    release(args)
    # Also check a veto when possible in every panel, independent of any target spelling.
    for batch in plan["panels"].values():
        for stamp in batch.values():
            out = outputs[stamp]
            if out["offered"] and out["texts"][policy.PARENT] == out["texts"][policy.PRIMARY]:
                direct.add(stamp)
                break
    for i, stamp in enumerate(sorted(direct), 1):
        image = Path(plan["images"][stamp])
        dest = home / "direct" / (stamp + ".json")
        spec = dict(protocol=version, image=stamp)
        item = old.prior.memo(dest, spec, transcribe, args, inputs)
        checked_outputs(item, parents[stamp], outputs[stamp])
        print(model, i, "of", len(direct), "image-only matches", flush=True)
    del engine
    release(args)
    for stamp, item in outputs.items():
        item.update(verified={m: int(m == policy.PRIMARY and stamp in direct)
                              for m in policy.METHODS})
    path = home / "blocks.json"
    if not args.cached and not path.exists():
        save(path, outputs)
    if read(path) != outputs:
        raise ValueError("Expanded decisions changed")
    inputs[str(path)] = digest(path)


@torch.inference_mode()
def run(cfg, args):
    plan, parents = settings(cfg, args)
    if args.plan:
        return
    regions = auxiliary(cfg, args, plan)
    release(args)
    for model in MODELS:
        predict(cfg, args, plan, parents[model], regions, model)
    save(args.output / "inputs.json", dict(inputs=plan["inputs"], driver=digest(__file__),
                                          device=args.device))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/expanded"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--run", action="store_true")
    args = cli.parse_args()
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    run(config, args)
