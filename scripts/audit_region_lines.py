#!/usr/bin/env python3
"""How much can changing a vertical interval repair in an existing spotting output?"""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
from unicodedata import normalize

from score_public_mini import paired
from ocr_mech.adapters import region_ocr
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions.field_check import pair_widths
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics.behavior import distance
from ocr_mech.report.evidence_tables import MODELS, write_table


BATCHES = {
    "val": ("center", {"hwdb_followup": 512, "vis_followup": 224}),
    "test": ("transfer", {"hwdb_test8": 920, "hwdb_passage": 311, "vis_transfer": 192}),
}


def intervals(boxes):
    """Any horizontal band is equivalent to a consecutive range of unique y coordinates."""
    levels = sorted({b["y"] for b in boxes})
    for i, low in enumerate(levels):
        for high in levels[i:]:
            text = "".join(b["text"] for b in boxes if low <= b["y"] <= high)
            if text and "�" not in text:
                yield text


def diagnose(gt, raw, record):
    pred = record["pred"] or raw
    copied = pair_widths(pred, raw)[0]
    norm, body = normalize("NFKC", gt), letters(gt)
    raw_edits, edits = distance(gt, raw), distance(gt, pred)
    content_edits = distance(body, letters(pred))
    lost = gt == raw and pred != raw
    nfkc = lost and norm == normalize("NFKC", pred)
    symbols = lost and not nfkc and not content_edits
    bad = lost and bool(content_edits)
    width = distance(gt, copied)
    result = dict(
        n=1, chars=len(gt), original_edits=raw_edits, region_edits=edits,
        original_content=distance(body, letters(raw)), region_content=content_edits,
        original_nfkc=distance(norm, normalize("NFKC", raw)),
        region_nfkc=distance(norm, normalize("NFKC", pred)),
        width_changes=copied != pred, width_edits=width,
        width_improves=width < edits, width_worsens=width > edits,
        width_rescues=pred != gt and copied == gt, width_harms=pred == gt and copied != gt,
        lost=lost, lost_nfkc=nfkc, lost_symbols=symbols, lost_content=bad,
        failed=not record["pred"], truncated=record["truncated"],
    )
    if "boxes" not in record:
        return result
    boxes = record["boxes"]
    if boxes != region_ocr.parse_spots(record["raw"]):
        raise ValueError("Saved boxes no longer parse")
    fixed = region_ocr.assemble(boxes, "center")
    expected = "" if record["truncated"] or "�" in fixed else fixed
    if expected != record["pred"]:
        raise ValueError("Center selection changed")
    options = {pred}
    if not record["truncated"]:
        options.update(intervals(boxes))
    best = min(distance(gt, s) for s in options)
    best_content = min(distance(body, letters(s)) for s in options)
    return dict(
        result, no_box=not boxes, multiple_boxes=len(boxes) > 1,
        choices=len(options) > 1, best_edits=best, best_content=best_content,
        saved=edits - best, saved_content=content_edits - best_content,
        recoverable=best < edits, recoverable_content=best_content < content_edits,
        exact_recovered=edits > 0 and best == 0,
        content_recovered=content_edits > 0 and best_content == 0,
        lost_content_recovered=bad and best_content == 0,
    )


def batch(root, name, inputs):
    matrix, suites = BATCHES[name]
    directory = root / ("region-lines-" + name)
    sheet = directory / "region_lines.csv"
    spec = sheet.with_suffix(".inputs.json")
    saved = read(spec)
    inputs[str(spec)] = digest(spec)
    inputs[str(sheet)] = digest(sheet)
    if saved["output_sha256"] != inputs[str(sheet)]:
        raise ValueError("Changed region transcript summary")

    def checked(path):
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != saved["inputs"][str(path)]:
            raise ValueError(f"Changed input {path}")
        return path

    with sheet.open(encoding="utf8") as handle:
        scores = list(csv.DictReader(handle))
    expected_code = digest(region_ocr.__file__)
    for suite, count in suites.items():
        folder = root / matrix / suite
        path = checked(folder / "manifest.jsonl")
        rows = read_rows(path)
        if len(rows) != count:
            raise ValueError("Incomplete suite")
        for model in MODELS:
            raw = paired(checked(folder / model / "baseline.jsonl"), rows)
            summary = Counter()
            for i, r in enumerate(rows):
                k = r["sample_id"]
                item = read(checked(directory / suite / model / f"{i:05d}.json"))
                if (item["sample_id"] != k or item["protocol"]["code"] != expected_code
                        or ("boxes" in item["region"]) != (model != "ovis")):
                    raise ValueError("Inconsistent model or input")
                summary.update(diagnose(r["gt"], raw[k]["pred"], item["region"]))
            if summary["lost"] != sum(summary[k] for k in ("lost_nfkc", "lost_symbols", "lost_content")):
                raise ValueError("Loss categories do not partition the sample")
            for method, prefix in [("baseline", "original"), ("region", "region")]:
                row, = [v for v in scores if v["suite"] == suite and v["model"] == model
                        and v["reference"] == "baseline" and v["method"] == method]
                checks = dict(n="n", chars="chars", edits=prefix + "_edits",
                              letters_edits=prefix + "_content", nfkc_edits=prefix + "_nfkc")
                if method == "region":
                    checks.update(harmed="lost", truncated="truncated")
                    if int(row["unusable"]) + int(row["truncated"]) != summary["failed"]:
                        raise ValueError("Failure count differs")
                if any(int(row[k]) != summary[v] for k, v in checks.items()):
                    raise ValueError("Independent recount differs")
            yield dict(batch=name, suite=suite, model=model, **summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", choices=tuple(BATCHES), nargs="+", default=list(BATCHES))
    args = parser.parse_args()
    if len(set(args.batch)) != len(args.batch):
        parser.error("Do not repeat a batch")
    inputs = {__file__: digest(__file__)}
    count = write_table((row for b in args.batch for row in batch(args.root, b, inputs)), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))
    print(count, "independently reconciled summaries")


if __name__ == "__main__":
    main()
