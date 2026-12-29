#!/usr/bin/env python3
"""Test whether an automatic word box hides part of the first or final letter."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch

import probe_expanded_words as exhaustive
from probe_printed_blocks import load_image
from probe_spaced_blocks import memo
from probe_word_agreement import readers
import read_edge_words as edge
from read_expanded import PARENT, PRIMARY as EXPANDED
from run_hncd_config import load_config
from score_distributed import manifests
import score_expanded_words as scoring
from ocr_mech.config import digest, read, save
from ocr_mech.report.evidence_tables import MODELS, write_table


def settings(args):
    folder = args.root / "expanded"
    ref = folder / "inputs.json"
    receipt = read(ref)
    if (receipt["driver"] != digest(exhaustive.__file__) or receipt["device"] != args.device
            or any(digest(k) != v for k, v in receipt["inputs"].items())):
        raise ValueError("Require unchanged complete expanded results")
    before = read(folder / "plan.json")
    inputs = receipt["inputs"].copy()
    for file in (ref, __file__, edge.__file__, scoring.__file__):
        inputs[str(file)] = digest(file)
    result = dict(images=before["images"], panels=before["panels"], inputs=inputs)
    path = args.output / "plan.json"
    if args.plan and not args.cached and not path.exists():
        save(path, result)
    if read(path) != result or len(before["images"]) != 876:
        raise ValueError("Changed image set or settings")
    inputs[str(path)] = digest(path)
    return result


def combine(original, detail):
    outputs = dict(baseline=original["texts"]["baseline"], spaced_check=original["texts"][PARENT])
    size = len(detail["readings"]) if detail else 0
    values = dict(texts=outputs, edits=original["edits"], offered=original["offered"],
                  auxiliary_calls=original["auxiliary_calls"], words=original["words"],
                  strips=original["strips"], boundaries=size, checks={}, added={}, refused={},
                  verified=dict.fromkeys(edge.METHODS, 0))
    for key in edge.METHODS:
        if key == EXPANDED or not size:
            for name in ("texts", "added", "refused"):
                values[name][key] = original[name][EXPANDED]
        else:
            item = detail["decisions"][key]
            outputs[key] = item["pred"]
            values["added"][key] = item["added"]
            values["refused"][key] = item["refused"]
        values["checks"][key] = original["checks"][EXPANDED] + (size if key.startswith("edge_") else 0)
    values["verified"][EXPANDED] = original["verified"][EXPANDED]
    return values


def verify(output, item):
    expected = {k: output[k][edge.PRIMARY] for k in ("checks", "added", "refused")}
    expected.update(original=output["texts"]["baseline"], parent=output["texts"][PARENT],
                    expanded=output["texts"][EXPANDED], pred=output["texts"][edge.PRIMARY],
                    auxiliary_calls=output["auxiliary_calls"])
    if (any(item[k] != v for k, v in expected.items())
            or item["pp6_forwards"] < item["auxiliary_calls"]):
        raise ValueError("Live interval check differs")


def run_model(args, cfg, spec, model):
    home = args.output / model
    original = read(args.root / "expanded" / model / "blocks.json")
    settings_id = spec["inputs"][str(args.output / "plan.json")]
    if original.keys() != spec["images"].keys():
        raise ValueError("Missing previous images")
    pair = reader = None
    data, calls = {}, {}

    def extra():
        nonlocal pair
        if pair is None:
            pair = readers(cfg, model, args.device)
        return edge.inspect(*pair, load_image(image), parent, accepted,
                            cfg["runtime"]["max_new_tokens"]["text"], controls=True)

    def direct():
        nonlocal reader
        if reader is None:
            reader = edge.EdgeReader(deepcopy(cfg), model, "paragraph", args.device)
        return reader.read(image)

    for stamp, output in original.items():
        image = spec["images"][stamp]
        parent = output["texts"][PARENT]
        accepted = edge.active(parent, output["texts"][EXPANDED], output["edits"])
        if len(accepted) != output["added"][EXPANDED]:
            raise ValueError("Mismatched accepted letter count")
        detail = None
        if any(edge.boundary(e) for e in accepted):
            identity = dict(protocol=settings_id, model=model, image=stamp, active=accepted)
            calls[stamp] = identity
            if not args.plan:
                file = home / "extra" / (stamp + ".json")
                detail = memo(file, identity, extra, args, spec["inputs"])
        data[stamp] = combine(output, detail)
    print(model, len(calls), "images with accepted boundary words", flush=True)
    if args.plan:
        return
    del pair
    exhaustive.release(args)
    for i, (stamp, identity) in enumerate(calls.items(), 1):
        image = Path(spec["images"][stamp])
        file = home / "direct" / (stamp + ".json")
        item = memo(file, identity, direct, args, spec["inputs"])
        verify(data[stamp], item)
        data[stamp]["verified"][edge.PRIMARY] = 1
        print(model, i, "of", len(calls), "full reader matches", flush=True)
    del reader
    exhaustive.release(args)
    file = home / "blocks.json"
    if not file.exists() and not args.cached:
        save(file, data)
    if read(file) != data:
        raise ValueError("Changed output")
    spec["inputs"][str(file)] = digest(file)


def diagnostic(args, cfg):
    meta = args.output / "inputs.json"
    inputs = read(meta)["inputs"]

    def checked(path):
        if digest(path) != inputs[str(path)]:
            raise ValueError("Unverified record")
        return path

    spec = read(checked(args.output / "plan.json"))
    panels = {}
    for group, index in spec["panels"].items():
        for r in manifests(args.root, Path(cfg["bench_root"]), group, checked):
            stamp = index[r["sample_id"]]
            label = "target" if r["source"] == "chaos_bench_block" else "ordinary"
            if panels.setdefault(stamp, label) != label:
                raise ValueError("A repeated image has incompatible annotations")
    output = []
    for model in MODELS:
        observed = defaultdict(list)
        blocks = read(checked(args.output / model / "blocks.json"))
        for stamp, item in blocks.items():
            if not item["boundaries"]:
                continue
            path = args.output / model / "extra" / (stamp + ".json")
            reads = read(checked(path))["result"]["readings"]
            if len(reads) != item["boundaries"]:
                raise ValueError("Expected a read for each disputed word")
            for row in reads:
                for side in ("all", edge.boundary(row["edit"])):
                    observed[panels[stamp], side].append(row)
        for (panel, side), records in observed.items():
            stats = edge.outcomes(records)
            for name in ("unpadded", *edge.VIEWS):
                fields = {k + "_" + m: stats[k + "_" + name + "_" + m]
                          for k in ("vlm", "pp6", "joint") for m in ("old", "new")}
                output.append(dict(model=model, panel=panel, side=side, view=name,
                                   n=stats["n"], **fields))
    file = args.output / "edges.csv"
    print(write_table(output, file), "word edge summaries")
    save(file.with_suffix(".inputs.json"), dict(receipt=digest(meta), output=digest(file)))


@torch.inference_mode()
def run(args, cfg):
    spec = settings(args)
    for model in MODELS:
        run_model(args, cfg, spec, model)
    if not args.plan:
        save(args.output / "inputs.json", dict(inputs=spec["inputs"], driver=digest(__file__),
                                              device=args.device))


if __name__ == "__main__":
    import sys

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/word-edges"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    args = cli.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.score:
        scoring.run(args, driver=sys.modules[__name__], methods=edge.METHODS, primary=edge.PRIMARY)
        diagnostic(args, cfg)
    else:
        run(args, cfg)
