#!/usr/bin/env python3
"""Separate surface-form changes from the existing single-retry word decision."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from PIL import Image
import torch

from build_case_controls import LOCK, NAME, SUITES
import probe_case_transfer as case
import probe_word_agreement as earlier
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import word_literal, word_support
from ocr_mech.interventions.word_views import compact
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table


def canonical(text):
    word = word_literal.literal(text)
    return word.lower() if word.isascii() and word.isalpha() else word


def outputs(raw, auxiliary, gap):
    """Run only the original one-edit test before changing the display convention."""
    if gap is None and word_support.proposed(raw, auxiliary):
        raise ValueError("Missing required second reading")
    base = compact(raw["pred"])
    chosen = word_literal.decide(raw, auxiliary, gap)
    cap = auxiliary if case.case_candidate(raw, auxiliary) else chosen
    clean = chosen if raw["truncated"] else word_literal.literal(chosen)
    combined = clean if cap == chosen else cap
    if any(canonical(v) != canonical(chosen) for v in (cap, clean, combined)):
        raise ValueError("A format decision changed the spelling")
    return dict(raw=base, pp6=auxiliary, gap_once=chosen, strip_only=clean,
                case_after=cap, format_once=combined)


@torch.inference_mode()
def transcribe(ctx, reader, image):
    raw = case.native(ctx, image)
    aux = compact(reader.read(image)[0])
    gap = word_literal.read_gap(ctx, image) if word_support.proposed(raw, aux) else None
    return outputs(raw, aux, gap)["format_once"]


def scores(rows, preds):
    if len(rows) != len(preds) or not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected one reading per distinct word")
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        indices = [i for i, r in enumerate(rows) if kind in ("all", r["kind"])]
        cases = [rows[i] for i in indices]
        values = [preds[i] for i in indices]
        for ref, method in (
            ("raw", "raw"), ("raw", "pp6"), ("raw", "gap_once"), ("raw", "format_once"),
            ("gap_once", "strip_only"), ("gap_once", "case_after"), ("gap_once", "format_once"),
        ):
            norm = sum(canonical(x[method]) == canonical(r["gt"])
                       for r, x in zip(cases, values, strict=True))
            yield dict(kind=kind, canonical_exact=norm, **differences(cases, values, ref, method))


def verified(path, expected, inputs):
    checksum = digest(path)
    if expected[str(path)] != checksum:
        raise ValueError(f"Source changed at {path}")
    inputs[str(path)] = checksum
    return read(path)


def source(root, name, config, inputs):
    path = root / name
    meta = path.with_suffix(".inputs.json")
    inputs[str(meta)] = digest(meta)
    data = read(meta)
    manifest = data["inputs"]
    if manifest[str(config)] != inputs[str(config)] or digest(path) != data["output"]:
        raise ValueError(f"Inconsistent previous scores at {path}")
    inputs[str(path)] = data["output"]
    with path.open() as fh:
        parent = {}
        for r in csv.DictReader(fh):
            if r["reference"] != "raw" or r["method"] not in ("raw", "pp6", "gap_once"):
                continue
            if r.get("form", "all") != "all":
                continue
            key = (r.get("suite", NAME), r.get("kind", "all"), r["model"], r["method"])
            if key in parent:
                raise ValueError("Duplicated parent comparison")
            parent[key] = r
    return manifest, parent


def batch(args, bench, inputs):
    root = args.root
    first, original = source(root, "word-agreement/effects.csv", args.config, inputs)
    last, later = source(root, "case-transfer/scores.csv", args.config, inputs)
    prior = {**original, **later}
    roster = bench / "word_regions" / (NAME + ".jsonl")
    spec = verified(LOCK, last, inputs)
    inputs[str(roster)] = digest(roster)
    if inputs[str(roster)] != spec["file"] or inputs[str(roster)] != last[str(roster)]:
        raise ValueError("Changed word manifest")
    verified_code = set()
    used = set()
    for suite in (*SUITES, "extra_form", NAME):
        rows = read_rows(roster) if suite == NAME else earlier.roster(bench, suite)
        keys = {r["sample_id"] for r in rows}
        if len(keys) != len(rows) or used & keys:
            raise ValueError("Repeated word inputs")
        used.update(keys)
        for model in MODELS:
            predictions = []
            for r in rows:
                file = model + "/" + r["sample_id"] + ".json"
                if suite == NAME:
                    entry = verified(root / "case-transfer" / file, last, inputs)
                    item, identity = entry["result"], entry["spec"]
                else:
                    entry = verified(root / "word-agreement" / suite / file, first, inputs)
                    item, identity = entry["item"], entry["protocol"]
                    for p, checksum in identity["code"].items():
                        if p not in verified_code:
                            inputs[p] = digest(p)
                            verified_code.add(p)
                        if inputs[p] != checksum:
                            raise ValueError("Word source code changed")
                if identity["sample"] != r["sample_id"] or identity["pixels"] != r["pixel_sha256"]:
                    raise ValueError("Mismatched word identity")
                predictions.append(outputs(item["raw"], item["auxiliary"], item["gap"]))
            for result in scores(rows, predictions):
                if result["reference"] == "raw" and result["method"] != "format_once":
                    old = prior.pop((suite, result["kind"], model, result["method"]))
                    for key in ("n", "groups", "chars", "exact", "edits", "rescued", "harmed"):
                        if result[key] != int(old[key]):
                            raise ValueError(f"Earlier {key} does not reproduce")
                yield dict(suite=suite, model=model, **result)
    if prior or len(used) != 2042:
        raise ValueError("Missing comparisons")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--model", choices=MODELS, default="paddle18")
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Single word in plain text")
    mode.add_argument("--output", type=Path, help="Paired checks on all recorded word sets")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.image:
        torch.manual_seed(cfg["seed"])
        vlm, pp6 = earlier.readers(cfg, args.model, args.device)
        with Image.open(args.image) as im:
            print(transcribe(vlm, pp6, im.convert("RGB")))
    else:
        sources = [args.config, __file__, case.__file__, earlier.__file__,
                   word_literal.__file__, word_support.__file__]
        checks = {str(path): digest(path) for path in sources}
        records = list(batch(args, Path(cfg["bench_root"]), checks))
        print(write_table(records, args.output), "word format comparisons")
        save(args.output.with_suffix(".inputs.json"), dict(inputs=checks, output=digest(args.output)))
