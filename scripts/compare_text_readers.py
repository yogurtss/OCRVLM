#!/usr/bin/env python3
"""Test whether the app improves on standalone PP6 and simple word substitutions."""

from argparse import ArgumentParser, Namespace
import csv
from math import isclose
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
from transformers import AutoTokenizer

from audit_checked_mini import batches, adjusted
import benchmark_checked_mini as bench
import probe_grid_auxiliary as grid
import probe_printed_blocks as printed
from probe_spaced_blocks import commit, memo
from run_hncd_config import load_config
from score_grid_auxiliary import verify_image, matrix_data
from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import printed_words, word_consensus as words
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


LINES = ("pp6_raw", "pp6_grid", "vlm_grid")
BLOCKS = ("pp6_lines", "pp6_votes", "copy_agreement", "copy_votes")


def controls(ctx, original, strips, limit):
    """No proposal changes the final reader itself. No word/case labels are available."""
    claims = words.proposals(original, strips)

    def transfer(method):
        edits = claims[method]
        return (commit(ctx, original, edits, limit) or original) if edits else original

    return dict(pp6_lines=words.complete(strips), pp6_votes=words.complete(strips, "replicated"),
                copy_agreement=transfer("agreement"), copy_votes=transfer("replicated"))


def observe(reader, kind, path):
    with Image.open(path) as src:
        im = src.convert("RGB")
    if kind == "line":
        selected, info = grid.views(im)
        return dict(info, **grid.read_pair(reader, im, selected, info["masked"]))
    if kind != "paragraph":
        raise ValueError("PP6 control only supports single lines and paragraphs")
    return list(printed_words.detected_words(reader, im))


def collect(args, cfg, split, rows, cases, files):
    opts = Namespace(root=args.root / "printed")
    settings = grid.protocol(args)
    selected = [(r, c) for r, c in zip(rows, cases, strict=True) if c.kind in ("line", "paragraph")]
    inputs, matches = {}, 0
    net = None

    def generate():
        nonlocal net
        if net is None:
            net = LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], args.device)
        return observe(net, case.kind, case.path)

    for i, (row, case) in enumerate(selected, 1):
        where = args.output / split / f"{case.index:03d}.json"
        detail = printed.protocol(args, case.path)
        meta = dict(driver=digest(__file__), identity=case.key, kind=case.kind, grid=settings,
                    print=detail, seed=cfg["seed"])
        record = memo(where, meta, generate, args, files)
        if split == "lock" and case.kind == "paragraph" and row["source"] in printed.SOURCES:
            older = printed.entry_path(opts, "mini", row, "pp6")
            files[str(older)] = digest(older)
            if printed.checked(older, detail) != record:
                raise ValueError("Earlier PP6 output or location differs")
            matches += 1
        inputs[case.key] = record
        if i % 50 == 0 or i == len(selected):
            print(split, i, "of", len(selected), "matched", matches, flush=True)
    if len(inputs) != len(selected) or matches != (192 if split == "lock" else 0):
        raise ValueError("Missing cases for controls")
    return inputs


def single(args, cfg, split, model, lines, observed, files):
    suite = "vis_check" if split == "lock" else "vis_dev"
    root = args.root / "history"
    bench_root = Path(cfg["bench_root"])
    records, systems = matrix_data(root, model, [suite], bench_root, files)
    path = root/suite/model/"run.json"
    files[str(path)] = digest(path)
    run = read(path)
    method = "grid_line" if split == "lock" else "line_prefilter"
    if ((run["model"], run["runtime"], run["seed"], run["methods"][method]) !=
            (cfg["models"][model], cfg["runtime"], cfg["seed"], cfg["optional_methods"][method])):
        raise ValueError("Different historical line settings")
    roster = {r["sample_id"]: r for r in records}
    data = {}
    for r in lines:
        k = r["sample_id"]
        if not all(r[t] == roster[k][t] for t in ("gt", "image", "group_id", "task")):
            raise ValueError("Mismatched line image or reference")
        evidence = observed[k]
        native = systems["baseline"][k]
        vlm = systems[method][k]
        if split == "dev" and not evidence["masked"]:
            vlm = dict(native, masked_input=False)
        with Image.open(bench_root/r["image"]) as im:
            verify_image(im.convert("RGB"), vlm, evidence)
        data[k] = dict(pp6_raw=evidence["raw"], pp6_grid=evidence["pred"],
                       vlm_grid=vlm["pred"], original=native["pred"])
    if len(data) != 90:
        raise ValueError("Missing line comparisons")
    return data


def pair_scores(split, model, groups, data, variants, upstream, scores):
    for kind, methods in (("line", LINES), ("paragraph", BLOCKS)):
        matched = {k: v for k, v in groups.items() if k[1] == kind}
        by_dataset = {(bench.scoring.DATASETS | bench.scoring.LOCAL)[k[0]]: group
                      for k, group in matched.items()}
        if len(by_dataset) != len(matched):
            raise ValueError("Overlapping data sources")
        subset = [r["sample_id"] for batch in matched.values() for r in batch]
        for arm in methods:
            batch = {k: dict(original=variants[k][arm], spaced=data[k]["original"],
                             pred=data[k]["pred"], pp6=0) for k in subset}
            for r in bench.summarize(matched, batch, model, upstream):
                key = model, r["dataset"], r["task"]
                saved = scores[key]
                for left, right in (("baseline", "spaced"), ("score", "score")):
                    if not isclose(float(saved[left]), r[right], abs_tol=1e-12, rel_tol=0):
                        raise ValueError("Native and checked endpoints drifted")
                out = {k: v for k, v in r.items() if k not in ("spaced", "baseline", "pp6_forwards")
                       and not k.startswith("vs_spaced_")}
                empty = sum(not variants[t["sample_id"]][arm] for t in by_dataset[key[1]])
                yield dict(split=split, reference=arm, baseline=r["spaced"], reference_score=r["baseline"],
                           empty=empty, **out)


def compare(args, cfg, split, rows, cases, observed, files, upstream):
    directory = args.root/("checked-direct" if split == "lock" else "checked-dev")
    receipt = directory / "scores.inputs.json"
    source = directory / "scores.csv"
    meta = read(receipt)
    if meta["split"] != split or digest(source) != meta["output"] or meta["revisions"] != REVISIONS:
        raise ValueError("Changed direct scores")
    files[str(receipt)] = digest(receipt)
    files[str(source)] = digest(source)
    with source.open(encoding="utf8") as fp:
        scores = {(r["model"], r["dataset"], r["task"]): r for r in csv.DictReader(fp)}
    groups = batches(rows, cases, set())
    lines = [r for r, c in zip(rows, cases, strict=True) if c.kind == "line"]
    opts = Namespace(output=directory, device=args.device, split=split, cached=True)
    checks, output = {}, []
    for model in MODELS:
        data = bench.inference(opts, cfg, model, cases, checks)
        variants = single(args, cfg, split, model, lines, observed, files)
        if any(v["original"] != data[k]["original"] for k, v in variants.items()):
            raise ValueError("Different line baseline")
        tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
        ctx = SimpleNamespace(tok=tok, encode=lambda s: tok.encode(s, add_special_tokens=False))
        for case in cases:
            if case.kind == "paragraph":
                k = case.key
                variants[k] = controls(ctx, data[k]["original"], observed[k],
                                       cfg["runtime"]["max_new_tokens"]["text"])
        output.extend(pair_scores(split, model, groups, data, variants, upstream, scores))
        print(split, model, "comparisons", len(output), flush=True)
    if any(meta["inputs"][k] != v for k, v in checks.items()):
        raise ValueError("Changed primary input")
    files.update(checks)
    return list(adjusted(output, 57))


def main(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.run and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    paths, output = {}, []
    args.cached = not args.run
    upstream = upstream_pairs(args.upstream_root) if args.score else None
    for split in ("lock", "dev"):
        rows, cases = bench.roster(Path(cfg["bench_root"]), paths, split)
        observed = collect(args, cfg, split, rows, cases, paths)
        if args.score:
            output.extend(compare(args, cfg, split, rows, cases, observed, paths, upstream))
    receipt = args.output / "inputs.json"
    if args.run:
        if receipt.exists() and read(receipt) != paths:
            raise ValueError("Changed inputs for a completed control run")
        save(receipt, paths)
        return
    if args.cached and not args.score:
        if read(receipt) != paths:
            raise ValueError("Changed inputs for cached control run")
        return
    if any(paths[k] != v for k, v in read(receipt).items()):
        raise ValueError("Different PP6 inputs")
    output_path = args.output/"scores.csv"
    print(write_table(output, output_path), output_path)
    save(args.output/"scores.inputs.json", dict(inputs=paths, output=digest(output_path), revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/text-readers"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    modes = cli.add_mutually_exclusive_group(required=True)
    for key in ("run", "cached", "score"):
        modes.add_argument("--"+key, action="store_true")
    main(cli.parse_args())
