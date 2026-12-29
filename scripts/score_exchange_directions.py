#!/usr/bin/env python3
"""Check both transplant directions together using the locked source and paired outputs."""

import argparse
from pathlib import Path

from probe_margin_exchange import measure, prepare
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import exchange_directions as decision
from ocr_mech.metrics import margin_exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


def rows(args, inputs):
    manifest = args.root / "effects.inputs.json"
    record = read(manifest)
    inputs[str(manifest)] = digest(manifest)
    if record["output_sha256"] != digest(args.root / "effects.csv"):
        raise ValueError("Unexpected exchange scores")
    expected = record["inputs"]
    for split, suite in (("test", "hwdb_test8"), ("recheck", "hwdb_recheck")):
        hashes = {str(args.source): digest(args.source), "metrics": digest(margin_exchange.__file__)}
        pairs, _, links, labels = prepare(args, args.bench, split, suite, hashes)
        if any(expected.get(k) != v for k, v in hashes.items()):
            raise ValueError("Expected the original registration and source")
        inputs.update(hashes)
        for model in MODELS:
            observations = {"swapped": [], "swapped_reflected": []}
            targets = []
            for pair in pairs:
                samples = {k: [] for k in observations}
                other = {edge.index for edge in pair}
                other.update(
                    link["donor"] for edge in pair for side, link in links[edge.index].items()
                    if side != edge.side
                )
                other.difference_update(edge.neighbor for edge in pair)
                for target, donor in (pair, pair[::-1]):
                    path = args.root / split / model / (target.key + ".json")
                    inputs[str(path)] = digest(path)
                    if inputs[str(path)] != expected.get(str(path)):
                        raise ValueError(f"Unscored exchange output {path}")
                    data = read(path)
                    cfg = data["protocol"]
                    if cfg["host"] != target.state() or cfg["source"] != donor.state():
                        raise ValueError(f"Direction mismatch at {path}")
                    item = data["item"]
                    checks = measure(item, labels, links, target, donor)["items"]
                    targets.append(checks)
                    for key, part in samples.items():
                        part.append(decision.witnesses(
                            item["reads"], labels, target.neighbor, donor.neighbor, other, checks, key,
                        ))
                for key, part in samples.items():
                    observations[key].append(part)
            for cond, values in observations.items():
                yield dict(
                    split=split, model=model, condition=cond, **decision.summarize(values),
                    **decision.target_changes(targets, cond),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence/exchange"))
    p.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    inputs = {"driver": digest(__file__), "decision": digest(decision.__file__)}
    print(write_table(rows(args, inputs), args.output), "reciprocal comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    main()
