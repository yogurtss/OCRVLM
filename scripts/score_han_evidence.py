#!/usr/bin/env python3
"""Join all paired hypotheses, including all unchanged and ineligible rows."""

import argparse
import csv
from pathlib import Path

from probe_han_evidence import DEFAULT_MODELS, SETS, records
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.han_evidence import disputes
from ocr_mech.metrics import han_evidence


def evaluate(options, inputs):
    cfg = load_config(options.config)
    pinned = read(options.traces / "inputs.json")
    for group in options.groups:
        for m in options.models:
            for suite, rows, current, ctc in records(cfg, options.root, group, m, inputs):
                observations = {}
                for row in rows:
                    key = row["sample_id"]
                    base, other = current[key]["pred"], ctc[key]["pred"]
                    if not disputes(base, other):
                        continue
                    path = options.traces / suite / m / (key + ".json")
                    result = read(path)
                    protocol = result["protocol"]
                    inputs[str(path)] = digest(path)
                    expected = dict(
                        image=row["pixel_sha256"],
                        model=cfg["models"][m],
                        base=base,
                        ctc_text=other,
                        id=key,
                    )
                    if inputs[str(path)] != pinned[str(path)] or any(
                        protocol[k] != value for k, value in expected.items()
                    ):
                        raise ValueError(f"Different probe for {key}")
                    observations[key] = result["item"]
                for score in han_evidence.summarize(rows, current, ctc, observations):
                    yield dict(
                        group=group,
                        model=m,
                        suite=suite,
                        device=protocol["device"] if observations else "",
                        **score,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--groups", nargs="+", required=True, choices=SETS)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--traces", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    inputs = {"driver": digest(__file__), "metrics": digest(han_evidence.__file__)}
    results = list(evaluate(args, inputs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    save(args.output.with_suffix(".inputs.json"), inputs)
    print(len(results), "comparisons")
