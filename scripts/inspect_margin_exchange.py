#!/usr/bin/env python3
"""Inspect every paired intervention locally, without re-running the model or exporting data."""

import argparse
from pathlib import Path

from probe_margin_exchange import measure, prepare, read_image
from ocr_mech.config import digest, read
from ocr_mech.data import margin_exchange
from ocr_mech.metrics import margin_exchange as scores
from ocr_mech.report.evidence_tables import MODELS
from ocr_mech.report.margin_cases import phrases, render, store_image

ROOT = Path(__file__).resolve().parents[1]


def cases(args, pinned):
    for split, suite in (("test", "hwdb_test8"), ("recheck", "hwdb_recheck")):
        hashes = {str(args.source): digest(args.source), "metrics": digest(scores.__file__)}
        pairs, rows, links, labels = prepare(args, args.bench, split, suite, hashes)
        if any(pinned.get(k) != v for k, v in hashes.items()):
            raise ValueError("Use the original paths, scoring script and registration results")
        for i, pair in enumerate(pairs, start=1):
            for target, donor in (pair, pair[::-1]):
                host = read_image(args.bench, rows[target.key])
                source = read_image(args.bench, rows[donor.key])
                views, debug = margin_exchange.conditions(host, target, source, donor)
                refs = dict(
                    target=labels[target.index], own=labels[target.neighbor], alien=labels[donor.neighbor]
                )
                other = {donor.index} | {
                    v["donor"] for edge in pair for side, v in links[edge.index].items()
                    if side != edge.side
                }
                excluded = [labels[j] for j in other - {target.index, target.neighbor, donor.neighbor}]
                entries = {}
                for model in MODELS:
                    path = args.root / split / model / (target.key + ".json")
                    if digest(path) != pinned.get(str(path)):
                        raise ValueError(f"Unscored prediction file {path}")
                    output = read(path)
                    item, protocol = output["item"], output["protocol"]
                    if (
                        protocol["host"] != target.state() or protocol["source"] != donor.state()
                        or protocol["code"][0] != digest(margin_exchange.__file__)
                        or any(item[k] != v for k, v in debug.items())
                        or set(views) != set(item["reads"])
                    ):
                        raise ValueError("Changed inputs or swapped condition")
                    stats = measure(item, labels, links, target, donor)
                    entries[model] = dict(
                        conditions=phrases(item["reads"], refs, excluded, stats["items"]),
                        switched=stats["effects"]["switched"],
                        duplicate=stats["duplicate"],
                    )
                yield dict(
                    split=split, pair=i, target=target.key, donor=donor.key, side=target.side,
                    refs=refs, entries=entries, **debug,
                    images={k: store_image(args.output, v) for k, v in views.items()},
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence/exchange"))
    p.add_argument("--alignment", type=Path, default=Path("runs/evidence/alignment"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/inspect"))
    args = p.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / "runs").resolve()):
        p.error("This inspection contains real handwriting and transcripts. Store it under runs/.")
    manifest = read(args.root / "effects.inputs.json")
    if manifest["output_sha256"] != digest(args.root / "effects.csv"):
        raise ValueError("Stale effect table")
    entries = list(cases(args, manifest["inputs"]))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    out = args.output / "index.html"
    out.write_text(render(template, entries), encoding="utf8")
    print(len(entries), "local cases", out)


if __name__ == "__main__":
    main()
