#!/usr/bin/env python3
"""Test whether hiding non-adjacent printed words helps a frozen VLM transcribe a paragraph."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import gc
from pathlib import Path

from PIL import Image
import torch

import benchmark_paragraph_gaps as gap
from probe_spaced_blocks import memo
import read_partial_context as single
from run_hncd_config import load_config
from ocr_mech.config import digest, save, read
from ocr_mech.metrics import partial_context as match
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.metrics.target_spelling import occurrences
from ocr_mech.report.evidence_tables import MODELS, write_table


@torch.inference_mode()
def predict(args, cfg, model, rows, files):
    stamp = dict(driver=digest(__file__), code=[digest(m.__file__) for m in (single, gap, gap.single, match)],
                 stage=args.stage, reader=gap.bench.direct.protocol(cfg, model, args.device))
    parent = args.output / args.stage / model
    prog = parent / "settings.json"
    if not prog.exists() and not args.cached:
        save(prog, stamp)
    if read(prog) != stamp:
        raise ValueError("Changed settings")
    files[str(prog)] = digest(prog)
    outputs, reader = {}, None
    for j, row in enumerate(rows):
        key = row["sample_id"]
        path = Path(cfg["bench_root"]) / row["image"]
        if digest(path) != files[str(path)]:
            raise ValueError("Changed input")
        target = parent / f"{j:03d}.json"
        identity = dict(key=key, image=files[str(path)], stamp=files[str(prog)])
        if not args.cached and not target.exists() and reader is None:
            reader = single.PartialReader(deepcopy(cfg), model, args.device)
            net = reader.decoder.adapter.model
            if net.training or any(p.requires_grad for p in net.parameters()):
                raise ValueError("Unfrozen model")
        result = memo(target, identity, lambda: reader.read(path, controls=True), args, files)
        if (set(result["decisions"]) != set(match.METHODS) or result["forwards"] not in (1, 8)
                or result["pred"] != result["decisions"][single.PRIMARY]["pred"]
                or (set(result["views"]) != (set(match.SPLITS) if result["tiles"] else set()))):
            raise ValueError("Incomplete partition")
        outputs[key] = result
        if (j+1) % 6 == 0 or j+1 == len(rows):
            print(model, args.stage, j+1, "of", len(rows), flush=True)
    if len(outputs) != len(rows):
        raise ValueError("Duplicate image")
    return outputs


def summarize(model, rows, outputs, pair):
    """Score the always-returned paragraph, never the concatenation of partial outputs."""
    keys = [r["sample_id"] for r in rows]
    systems = {"baseline": {k: outputs[k]["original"] for k in keys}}
    systems.update({n: {k: outputs[k]["decisions"][n] for k in keys} for n in match.METHODS})
    comparisons = [(m, m, False) for m in systems]
    comparisons.extend(("baseline", m, True) for m in match.METHODS)
    comparisons.append(("contiguous", "alternate", True))
    panels = list(measure(rows, systems, pair, comparisons))
    direct = {x["method"]: x for x in panels if x["method"] == x["reference"]}
    for item in panels:
        ref, method = item["reference"], item["method"]
        if method == ref and ref != "baseline":
            continue
        metric = item["metric"]
        before, after = [direct[m][metric] for m in (ref, method)]
        fields = "dataset metric n groups changed wins losses rescued harmed delta".split()
        stats = {k: item[k] for k in fields}
        stats.update(ci_low=item.get("ci_low", 0), ci_high=item.get("ci_high", 0))
        extra = () if method == "baseline" else single.required(method)
        runs = [v for k in keys for n in extra for v in outputs[k]["views"].get(n, [])]
        decisions = [systems[method][k] for k in keys]
        active = sum(bool(extra and outputs[k]["views"]) for k in keys)
        if metric == "visible_rate":
            for name in ("visible", "spans", "both", "prior_only"):
                stats[name] = direct[method][name]
            old, new = (systems[n] for n in (ref, method))
            counts = Counter()
            for row in rows:
                k = row["sample_id"]
                for s in row["spans"]:
                    a, b = (s["visible"] in t[k]["pred"] for t in (old, new))
                    counts["lost_hits"] += a and not b
                    counts["restored_hits"] += b and not a
            stats.update(counts)
        yield dict(model=model, reference=ref, method=method, before=before, score=after,
                   extra_reads=len(runs), extra_tokens=sum(v["tokens"] for v in runs),
                   original_tokens=sum(outputs[k]["original"]["tokens"] for k in keys),
                   extra_caps=sum(v["capped"] for v in runs), active=active,
                   refused=sum(d.get("status", "").startswith("invalid") for d in decisions),
                   substitutions=sum(len(d.get("edits", [])) for d in decisions), **stats)


def preserved(image, boxes, spans):
    """Locate a unique view with every RGB value of a reference field unchanged, after inference."""
    result = {}
    for kind in match.SPLITS:
        parts = single.partitions(image, boxes, kind) if boxes else []
        for i, field in enumerate(spans):
            box = field["bbox_crop"]
            original = image.crop(box).tobytes()
            possible = [j for j, im in enumerate(parts) if im.crop(box).tobytes() == original]
            if len(possible) == 1:
                result[kind, i] = possible[0]
    return result


def targets(model, root, rows, outputs):
    """Separate recognizability in a partial view from success after returning to a full paragraph."""
    effects = {k: Counter() for k in ("alternate_baseline", "alternate_contiguous", "visible_in_place")}
    totals = defaultdict(Counter)
    for row in rows:
        item = outputs[row["sample_id"]]
        with Image.open(root / row["image"]) as source:
            image = source.convert("RGB")
        boxes = single.tiles(image) if item["tiles"] else []
        if len(boxes) != item["tiles"]:
            raise ValueError("Incorrect segmentation trace")
        spans, group = row["spans"], row["group_id"]
        positions = preserved(image, boxes, spans)
        for i, span in enumerate(spans):
            word = span["visible"]
            old = word in item["original"]["pred"]
            final = word in item["pred"]
            block = word in item["decisions"]["contiguous"]["pred"]
            effects["alternate_baseline"][group] += final - old
            effects["alternate_contiguous"][group] += final - block
            common = all((name, i) in positions for name in match.SPLITS)
            alone = {}
            for name in match.SPLITS:
                parts = item["views"].get(name, [])
                j = positions.get((name, i))
                text = parts[j]["pred"] if j is not None else ""
                others = [x["pred"] for k, x in enumerate(parts) if k != j]
                kept = word in text
                whole = bool(occurrences(text, word))
                after = word in item["decisions"][name]["pred"]
                alone[name] = kept
                totals[name].update(
                    spans=1, original=old, complete=int(j is not None),
                    in_view=kept, also_whole=whole, in_complement=j is not None and any(word in t for t in others),
                    new_in_view=kept and not old, new_kept=kept and not old and after,
                    after=after, common=int(common), common_original=common and old, common_kept=common and kept,
                    common_lost=common and old and not kept, common_new=common and kept and not old,
                    common_final=common and after,
                )
            if common:
                effects["visible_in_place"][group] += alone["alternate"] - alone["contiguous"]
    rows_out = [dict(model=model, layout=k, **counts) for k, counts in totals.items()]
    tests = []
    for name, values in effects.items():
        tests.append(dict(model=model, comparison=name, groups=len(values), difference=sum(values.values()),
                          wins=sum(x > 0 for x in values.values()), losses=sum(x < 0 for x in values.values()),
                          p_raw=float(exchange(values.values())) if values else 1.0))
    return rows_out, tests


def run(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    files = {str(args.config): digest(args.config)}
    rows = gap.roster(args, cfg, files)
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    print(args.stage, {k: len(g) for k, g in groups.items()}, flush=True)
    if args.plan:
        return
    pair = upstream_pairs(args.upstream_root)
    scores, checks, tests = [], [], []
    for model in MODELS:
        reads = predict(args, cfg, model, rows, files)
        for name, group in groups.items():
            evaluate = gap.bench.scoring.matrix_pair if name in gap.bench.scoring.LOCAL else pair
            scores.extend(summarize(model, group, reads, evaluate))
        found, terms = targets(model, Path(cfg["bench_root"]), groups["chaos_bench_block"], reads)
        checks.extend(found)
        tests.extend(terms)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    for item, value in zip(tests, holm([t["p_raw"] for t in tests]), strict=True):
        item["p_holm"] = value
    folder = args.output / args.stage
    hashes = {}
    for name, lines in (("scores", scores), ("fields", checks), ("tests", tests)):
        dest = folder / f"{name}.csv"
        print(write_table(lines, dest), dest)
        hashes[name] = digest(dest)
    save(folder / "inputs.json", dict(inputs=files, outputs=hashes, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=gap.STUDIES, required=True)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/partial-context"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())
