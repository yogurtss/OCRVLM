#!/usr/bin/env python3
"""Report suffix effects in free OCR, forced lexical contrasts, and cache exchange tests."""

import argparse
import csv
from pathlib import Path

from probe_future_context import signature, record
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.future_context import LOCK, SOURCE, items
from ocr_mech.metrics.future_context import summary, fidelity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=["paddle18", "paddle16", "ovis"])
    args = p.parse_args()
    cfg = load_config(args.config)
    if digest(SOURCE) != read(LOCK)["source"]:
        raise ValueError("Lexical pairs changed")
    scores, checks, inputs = [], [], {}
    for model in args.models:
        spec = signature(cfg, model, args.device)
        for language in ("en", "zh"):
            records = []
            for case in items():
                if case.language != language:
                    continue
                path = args.root / model / (case.key + ".json")
                item = record(path, dict(spec, id=case.key))
                records.append((case, item))
                inputs[str(path)] = digest(path)
            subset = [(c, r) for c, r in records if all(r["native"])]
            proof = [fidelity(r) for c, r in records]
            checks.append(
                dict(
                    model=model,
                    language=language,
                    n=len(records),
                    native=len(subset),
                    common=sum(r["common"] for r in proof),
                    min_columns=min(r["min_columns"] for r in proof),
                    **{
                        k: max(r[k] for r in proof)
                        for k in ("cache_identity", "shared_error", "batch_drift", "split_drift")
                    },
                )
            )
            for sample, pairs in (
                ("all", records),
                (
                    "native",
                    [(c, r) for c, r in subset if sum(t.group == c.group for t, x in subset) == 2],
                ),
            ):
                if sample == "native" and (not pairs or len(pairs) == len(records)):
                    continue
                scores.extend(
                    dict(model=model, language=language, sample=sample, **s) for s in summary(pairs)
                )
    for k, rows in (("effects", scores), ("checks", checks)):
        with (args.root / (k + ".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    save(args.root / "inputs.json", inputs)
    print(len(scores), "comparisons")


if __name__ == "__main__":
    main()
