#!/usr/bin/env python3
"""Check how often the two stopping rules still have a common past when one ends."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path

from audit_stopping_lengths import HISTORIES
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.metrics.behavior import distance
from ocr_mech.report.evidence_tables import write_table


def outcomes(target, full, isolated, stopped):
    """A shorter free reading may have emitted EOS, which is absent from the stored IDs."""
    a, b = full["ids"], isolated["ids"]
    size = min(len(a), len(b))
    k = len(stopped["ids"])
    if a[:k] != stopped["ids"]:
        raise ValueError("Only the endpoint may change")
    first = next((i for i in range(size) if a[i] != b[i]), size)
    # The letter prefix can agree even when different IDs encoded it.
    n = min(len(full["pred"]), len(isolated["pred"]))
    free = full["pred"][:n]
    left, right = (distance(target, word) for word in (free, stopped["pred"]))
    return ("shared" if first == size else "diverged"), Counter(
        n=1, chars=len(target), agreed_steps=first, compared_steps=size,
        free_edits=left, sync_edits=right, same_position=k == size, same_characters=free == stopped["pred"],
        wins=left > right, losses=left < right, sync_earlier=k < size, sync_later=k > size,
        first_cut_before_divergence=k < first, capped=full["truncated"] or isolated["truncated"],
    )


def generate(args, inputs):
    receipt = args.root/"stopping-lengths"/"inputs.json"
    table = receipt.parent/"length.csv"
    record = read(receipt)
    inputs.update({str(f): digest(f) for f in (receipt, table)})
    if record["outputs"][str(table)] != inputs[str(table)]:
        raise ValueError("Stale length statistics")
    selected = defaultdict(list)
    for p, h in record["inputs"].items():
        path = Path(p)
        if path.suffix == ".json" and path.parent.parent.parent == args.root/"decisions":
            if not path.exists() or digest(path) != h:
                raise ValueError("Modified stopping trace")
            inputs[str(path)] = h
            selected[path.parent.parent.name, path.parent.name].append(path)
    with table.open(encoding="utf8") as handle:
        expected = {(v["suite"], v["model"], v["start"], v["unit"]): v for v in csv.DictReader(handle)}
    if len(expected) != 36 or len(selected) != 9:
        raise ValueError("Incomplete study")
    for (suite, model), paths in selected.items():
        manifest = args.root/("center" if suite == "hwdb_followup" else "transfer")/suite/"manifest.jsonl"
        inputs[str(manifest)] = digest(manifest)
        if inputs[str(manifest)] != record["inputs"][str(manifest)]:
            raise ValueError("Changed references")
        rows = {r["sample_id"]: r for r in read_rows(manifest)}
        data = []
        for path in paths:
            case = read(path)
            sample = rows[path.stem]
            if (case["protocol"]["sample"], case["protocol"]["pixels"]) != (
                path.stem, sample["pixel_sha256"]
            ):
                raise ValueError("Incorrect base image")
            data.append((sample["gt"], case["item"]["readings"]))
        for start, end in HISTORIES.items():
            counts = {"shared": Counter(), "diverged": Counter()}
            for gt, reads in data:
                group, obs = outcomes(gt, reads[start], reads["isolated"], reads[end])
                counts[group].update(obs)
            for unit, fields in [("codepoints", ["n", "chars", "free_edits", "sync_edits", "wins", "losses"]),
                                 ("ids", ["n", "chars", "sync_edits"])]:
                old = expected[suite, model, start, unit]
                for field in fields:
                    if sum(x[field] for x in counts.values()) != int(old[field]):
                        raise ValueError("Different free or synchronous readings")
                field, key = ("same_position", "equal") if unit == "ids" else ("same_characters", "same_text")
                if sum(x[field] for x in counts.values()) != int(old[key]):
                    raise ValueError("Agreement counts differ")
            names = set().union(*counts.values())
            for group, values in counts.items():
                yield dict(suite=suite, model=model, start=start, past=group,
                           **{key: values[key] for key in sorted(names)})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/stopping-prefixes.csv"))
    args = cli.parse_args()
    files = {__file__: digest(__file__)}
    print(write_table(list(generate(args, files)), args.output), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=files, output=digest(args.output)))
