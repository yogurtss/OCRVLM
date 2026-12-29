#!/usr/bin/env python3
"""Check if the new spelling appears next to the words actually printed beside the target."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import benchmark_checked_mini as bench
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import word_consensus
from ocr_mech.metrics import spelling_neighbors as audit
from ocr_mech.report.evidence_tables import MODELS, write_table


NOTES = Path("configs/datasets/spelling_neighbors.lock.json")
EXPECTED = "0ebf182fff3505ddcc625b6fa69ec8f4f9d68a22846d5241833bd8b95445e636"
ARMS = ("original", "spaced", "pp6_lines", "pp6_votes", "checked")
CONTRASTS = [(k, k) for k in ARMS] + [(k, "checked") for k in ARMS[:-1]]


def roster(root, split, files):
    files[str(NOTES)] = digest(NOTES)
    if files[str(NOTES)] != EXPECTED:
        raise ValueError("Different crop annotations")
    notes = read(NOTES)[split]
    rows, cases = bench.roster(root, files, split)
    samples = [(r, c) for r, c in zip(rows, cases, strict=True) if r["source"] == "chaos_bench_block"]
    if set(notes) != {c.key for _, c in samples} or len(samples) != 88:
        raise ValueError("Wrong annotations")
    counts = Counter()
    for row, case in samples:
        for span, note in zip(row["spans"], notes[case.key], strict=True):
            lft, rgt, repeats = audit.neighbors(note)
            counts["labels"] += 1
            if span["prior"] != span["visible"]:
                counts.update(distinct=1, scorable=bool(lft or rgt), two=bool(lft and rgt),
                              repeated=bool(repeats), unknown=repeats is None)
    print(split, counts, flush=True)
    return samples, notes


def extract(path, receipt, inputs):
    inputs[str(path)] = digest(path)
    if inputs[str(path)] != receipt[str(path)]:
        raise ValueError("Different reading from recorded control")
    entry = read(path)
    if entry["digest"] != bench.direct.fingerprint(entry["result"]):
        raise ValueError("Changed prediction")
    return entry["identity"], entry["result"]


def predictions(root, samples, split, model, inputs):
    aux = root / "text-readers"
    folder = root / ("checked-direct" if split == "lock" else "checked-dev")
    proof, control = folder / "scores.inputs.json", aux / "inputs.json"
    for path in (proof, control, folder / "scores.csv"):
        inputs[str(path)] = digest(path)
    receipt = read(proof)
    pins = read(control)
    if receipt["split"] != split or receipt["output"] != inputs[str(folder / "scores.csv")]:
        raise ValueError("Different original comparison")
    data = {}
    for _, case in samples:
        filename = f"{case.index:03d}.json"
        identity, result = extract(folder / model / bench.app.PRIMARY / filename, receipt["inputs"], inputs)
        context, strips = extract(aux / split / filename, pins, inputs)
        expected = (case.key, model, inputs[str(case.path)], "paragraph", bench.app.PRIMARY)
        if (tuple(identity[k] for k in ("key", "model", "image", "scope", "method")) != expected or
                context["identity"] != case.key or context["kind"] != "paragraph"):
            raise ValueError("Inconsistent crop, reader or method")
        data[case.key] = dict(
            original=result["original"], spaced=result["strict"], checked=result["pred"],
            pp6_lines=word_consensus.complete(strips), pp6_votes=word_consensus.complete(strips, "replicated"),
        )
    return data


def run(args):
    cfg = load_config(args.config)
    inputs = {str(f): digest(f) for f in (args.config, __file__, audit.__file__, word_consensus.__file__)}
    output = []
    for split in bench.SPLITS:
        samples, notes = roster(Path(cfg["bench_root"]), split, inputs)
        if args.plan:
            continue
        comparisons = []
        for model in MODELS:
            data = predictions(args.root, samples, split, model, inputs)
            pairs = audit.evaluate([r for r, _ in samples], notes, data, CONTRASTS)
            comparisons.extend(dict(split=split, model=model, **pair) for pair in pairs)
        output.extend(audit.adjusted(comparisons, 12))
    if not args.plan:
        print(write_table(output, args.output), args.output)
        save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/spelling-neighbors.csv"))
    cli.add_argument("--plan", action="store_true")
    run(cli.parse_args())
