#!/usr/bin/env python3
"""Prevent duplicate horizontal coverage in frozen Paddle spotting for a centered line."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from PIL import Image
import torch

from audit_region_lines import BATCHES
from benchmark_frozen_mini import roster
from run_hncd_config import load_config
from score_public_mini import paired
from ocr_mech.adapters import region_ocr
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions.field_check import pair_widths
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.reader_contrast import outcomes
from ocr_mech.report.evidence_tables import write_table


SETS = {**BATCHES, "dev": ("history", {"vis_dev": 90}), "check": ("history", {"vis_check": 130})}
PADDLE = ("paddle18", "paddle16")


def geometry(result):
    """Restore x coordinates for every valid quad in the original generation order."""
    boxes = result["boxes"]
    text = result["raw"]
    if boxes != region_ocr.parse_spots(text):
        raise ValueError("Stored spotting parse changed")
    if not boxes or result["truncated"]:
        return []
    full = []
    for box, quad in zip(boxes, region_ocr._QUAD.findall(text), strict=True):
        xs = list(map(int, region_ocr._LOCATION.findall(quad)))[::2]
        full.append(dict(box, left=min(xs), right=max(xs)))
    return full


def compete(a, b):
    """Compare along x only. Vertical proximity determines which token range wins."""
    overlap = min(a["right"], b["right"]) - max(a["left"], b["left"])
    return 2 * overlap >= min(x["right"] - x["left"] for x in (a, b))


def proposals(boxes):
    low, high = region_ocr.REGIONS["center"]
    active = [i for i, b in enumerate(boxes)
              if low <= b["y"] < high and b["right"] > b["left"]]
    order = sorted(active, key=lambda i: abs(boxes[i]["y"] - (low + high) / 2))
    keep = []
    for i in order:
        if not any(compete(boxes[j], boxes[i]) for j in keep):
            keep.append(i)

    def joined(indices):
        text = "".join(boxes[i]["text"] for i in sorted(indices))
        return "" if "�" in text else text

    return dict(positive=joined(active), one=joined(order[:1]), overlap=joined(keep))


def best_subset(gt, chunks):
    """Minimum distance to any non-empty ordered subsequence of complete text boxes."""
    start = list(range(len(gt) + 1))
    best = None
    for chunk in chunks:
        # Keep the first box or append this box to any already nonempty subsequence.
        row = start if best is None else [min(a, b) for a, b in zip(start, best, strict=True)]
        for c in chunk:
            new = [row[0] + 1]
            for j, token in enumerate(gt, 1):
                new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (c != token)))
            row = new
        # Skipping this entire box is allowed only after a previous box was kept.
        best = row if best is None else [min(a, b) for a, b in zip(row, best, strict=True)]
    return None if best is None else best[-1]


def alternatives(raw, answer):
    boxes = geometry(answer)
    options = dict(region=answer["pred"], nearest=answer["nearest"], **proposals(boxes))
    fallback = {k: int(not v) for k, v in options.items()}
    returned = {k: v or raw for k, v in options.items()}
    for name in ("region", "overlap"):
        returned[name + "_width"] = pair_widths(returned[name], raw)[0]
        fallback[name + "_width"] = fallback[name]
    return dict(baseline=raw, **returned), fallback, boxes


def ceiling(gt, region, boxes):
    chunks = [b["text"] for b in boxes if "�" not in b["text"]]

    def oracle(target, chosen, parts):
        cost = distance(target, chosen)
        lower = best_subset(target, parts)
        return cost if lower is None else min(cost, lower)

    return dict(best_edits=oracle(gt, region, chunks), best_content=oracle(
        letters(gt), letters(region), map(letters, chunks)
    ))


def summary(rows, raw, results):
    systems, failures, counts = {}, Counter(), Counter()
    if len(rows) != len(raw) or set(raw) != {r["sample_id"] for r in rows}:
        raise ValueError("Repeated or missing inputs")
    for row, item in zip(rows, results, strict=True):
        k = row["sample_id"]
        if item["sample_id"] != k:
            raise ValueError("Unexpected input order")
        record = item["region"]
        preds, fallback, boxes = alternatives(raw[k]["pred"], record)
        failures.update(fallback)
        counts["truncated"] += record["truncated"]
        counts["zero_width"] += any(b["left"] == b["right"] for b in boxes)
        bounds = ceiling(row["gt"], preds["region"], boxes)
        counts.update(bounds)
        for name, pred in preds.items():
            if name in {"region", "nearest", "positive", "one", "overlap"} and not fallback[name]:
                if (distance(row["gt"], pred) < bounds["best_edits"]
                        or distance(letters(row["gt"]), letters(pred)) < bounds["best_content"]):
                    raise ValueError("Predicted text exceeds the available-box ceiling")
            systems.setdefault(name, {})[k] = pred
    for name, system in systems.items():
        stats = outcomes(rows, [systems["region"], system])
        stats.pop("probability")
        content = sum(distance(letters(r["gt"]), letters(system[r["sample_id"]])) for r in rows)
        yield dict(method=name, fallback=failures[name], content=content, **counts, **stats)


def matching_indices(rows, mini):
    """Use the locked mini identities rather than number of rows or folder names."""
    lookup = {r["sample_id"]: i for i, r in enumerate(rows)}
    keys = [r["sample_id"] for r in mini]
    if len(lookup) != len(rows) or len(set(keys)) != len(mini) or not set(keys) <= lookup.keys():
        raise ValueError("Missing or repeated mini input")
    indices = [lookup[k] for k in keys]
    for i, actual in zip(indices, mini, strict=True):
        if any(rows[i][k] != actual[k] for k in ("image", "gt", "group_id", "task")):
            raise ValueError("Mismatched mini identity")
    return indices


def region_only(rows, original, records):
    """Ovis provides no list of boxes. Report only its observed baseline and region read."""
    a, b = {}, {}
    failures = truncated = 0
    for row, rec in zip(rows, records, strict=True):
        k = row["sample_id"]
        if rec["sample_id"] != k or "boxes" in rec["region"]:
            raise ValueError("Expected a direct region transcription")
        a[k] = original[k]["pred"]
        b[k] = rec["region"]["pred"] or a[k]
        failures += not rec["region"]["pred"]
        truncated += rec["region"]["truncated"]
    for method, data in (("baseline", a), ("region", b)):
        stats = outcomes(rows, [b, data])
        stats.pop("probability")
        content = sum(distance(letters(r["gt"]), letters(data[r["sample_id"]])) for r in rows)
        yield dict(method=method, fallback=failures if data is b else 0,
                   truncated=truncated, content=content, **stats)


def audit(root, batch, inputs, bench):
    matrix, suites = SETS[batch]
    directory = root / ("region-lines-" + ("mini" if batch == "dev" else batch))
    sheet = directory / "region_lines.csv"
    spec = sheet.with_suffix(".inputs.json")
    inputs[str(spec)] = digest(spec)
    data = read(spec)
    inputs[str(sheet)] = digest(sheet)
    if data["output_sha256"] != inputs[str(sheet)]:
        raise ValueError("Changed source summary")

    def checked(path):
        inputs[str(path)] = digest(path)
        if data["inputs"][str(path)] != inputs[str(path)]:
            raise ValueError("Changed source output")
        return path

    with sheet.open(encoding="utf8") as handle:
        references = list(csv.DictReader(handle))
    expected = digest(region_ocr.__file__)
    for suite, n in suites.items():
        parent = root / matrix / suite
        rows = read_rows(checked(parent / "manifest.jsonl"))
        if len(rows) != n:
            raise ValueError("Expected complete suite")
        keep = []
        if batch == "check":
            full, cases = roster(bench, inputs)
            keep = matching_indices(rows, [full[c.index] for c in cases if c.kind == "line"])
            if len(keep) != 90:
                raise ValueError("Expected 90 locked line inputs")
        for model in ((*PADDLE, "ovis") if batch in ("dev", "check") else PADDLE):
            original = paired(checked(parent / model / "baseline.jsonl"), rows)
            records = [read(checked(directory / suite / model / f"{i:05d}.json")) for i in range(n)]
            if any(r["protocol"]["code"] != expected for r in records):
                raise ValueError("Region reader differs")
            calculate = region_only if model == "ovis" else summary
            for v in calculate(rows, original, records):
                if v["method"] in ("baseline", "region", "nearest"):
                    row, = [r for r in references if r["suite"] == suite and r["model"] == model
                            and r["reference"] == "baseline" and r["method"] == v["method"]]
                    if (int(row["edits"]), int(row["letters_edits"])) != (v["count_after"], v["content"]):
                        raise ValueError("Inputs no longer reproduce saved scores")
                yield dict(batch=batch, suite=suite, model=model, **v)
            if keep:
                subset = [rows[i] for i in keep]
                refs = {r["sample_id"]: original[r["sample_id"]] for r in subset}
                for v in calculate(subset, refs, [records[i] for i in keep]):
                    yield dict(batch="mini", suite=suite, model=model, **v)


@torch.inference_mode()
def transcribe(cfg, model, device, path, copy_width=False):
    reader = FrozenReader(cfg, model, "line", "baseline", device)
    spec = cfg["models"][model]
    adapter = reader.decoder.adapter
    ctx = line_context(spec, cfg["runtime"], device, adapter=adapter)
    with Image.open(path) as f:
        image = f.convert("RGB")
    result = region_ocr.recognize(
        adapter, ctx, [image], region_ocr.template_for(spec), ("center",),
        cfg["runtime"]["max_new_tokens"]["text"],
    )[0]["center"]
    pred = proposals(geometry(result))["overlap"]
    fallback = not pred
    if fallback or copy_width:
        raw = reader.read(path)["pred"]
        pred = raw if fallback else pair_widths(pred, raw)[0]
    return dict(pred=pred, fallback=fallback, requested_width_copy=copy_width)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--batch", choices=list(SETS), nargs="+", default=list(SETS))
    parser.add_argument("--model", choices=PADDLE, default="paddle18")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--copy-width", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.image:
        cfg = load_config(args.config)
        torch.manual_seed(cfg["seed"])
        record = transcribe(cfg, args.model, args.device, args.image, args.copy_width)
        print(json.dumps(record, ensure_ascii=False))
        return
    if args.copy_width or len(set(args.batch)) != len(args.batch):
        parser.error("Use --copy-width only with --image and do not repeat batches")
    inputs = {__file__: digest(__file__)}
    bench = Path(load_config(args.config)["bench_root"])
    rows = (r for batch in args.batch for r in audit(args.root, batch, inputs, bench))
    count = write_table(rows, args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
    print(count, "spotting summaries")


if __name__ == "__main__":
    main()
