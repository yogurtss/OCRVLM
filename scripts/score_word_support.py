#!/usr/bin/env python3
"""Estimate gains and costs of confirming word changes against an independent reader."""

import argparse
from pathlib import Path

import probe_word_controls as controls
from run_hncd_config import load_config
from ocr_mech.adapters.ctc import REVISION
from ocr_mech.config import digest, read, save
from ocr_mech.interventions import word_length, word_repair, word_support, word_views, word_vote
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table

CHECKS = (*word_support.SINGLE, *word_support.HYBRID)
REFERENCES = ("raw", "confirmed", "confirmed_insert", "pp6")
BASELINES = ("raw", "pp6", "separated", "confirmed", "confirmed_insert")


def systems(cfg, root, model, suite, rows, inputs):
    tag = root / "inputs.json"
    inputs[str(tag)] = digest(tag)
    pinned = read(tag)
    common = dict(
        roster=digest(controls.LOCK), runtime=cfg["runtime"], seed=cfg["seed"],
        driver=digest(controls.__file__),
        code=[digest(m.__file__) for m in (word_repair, word_views, word_vote)],
    )
    device = None
    for row in rows:
        key = row["sample_id"]
        results = {}
        for reader in (model, "pp6"):
            path = root / suite / reader / (key + ".json")
            inputs[str(path)] = digest(path)
            if pinned.get(str(path)) != inputs[str(path)]:
                raise ValueError(f"Unverified word read {path}")
            obj = read(path)
            protocol = obj["protocol"]
            device = device or protocol["device"]
            spec = REVISION if reader == "pp6" else cfg["models"][reader]
            expected = dict(common, device=device, id=key, model=spec, pixel=row["pixel_sha256"])
            if protocol != expected:
                raise ValueError(f"Different model, image, device, or procedure at {path}")
            results[reader] = obj["item"]
        obs, pp6 = results[model], results["pp6"]
        views = {k: int(word_support.needs_views(k, obs["raw"], pp6)) for k in CHECKS}
        yield word_support.choices(obs, pp6), views


def evaluate(rows, records):
    decisions, flags = zip(*records, strict=True)
    if len(rows) != len(decisions) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Pair every word exactly once")
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        ids = [i for i, r in enumerate(rows) if kind == "all" or r["kind"] == kind]
        part = [rows[i] for i in ids]
        preds = [decisions[i] for i in ids]
        for method in (*BASELINES, *CHECKS):
            ctc = method == "pp6" or method in word_support.HYBRID
            if method in CHECKS:
                extra = sum(flags[i][method] for i in ids)
            else:
                extra = 0 if method in ("raw", "pp6") else len(ids)
            refs = REFERENCES if method in CHECKS else ("raw",)
            for ref in refs:
                yield dict(
                    kind=kind, ctc=ctc, transformed_words=extra, transformed_views=5 * extra,
                    **differences(part, preds, ref, method),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--suites", choices=controls.SUITES, nargs="+", default=controls.SUITES)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    inputs = dict(driver=digest(__file__), policy=digest(word_support.__file__), length=digest(word_length.__file__))
    results = []
    for suite in args.suites:
        rows = controls.manifest(Path(cfg["bench_root"]), suite)
        for model in args.models:
            values = systems(cfg, args.root, model, suite, rows, inputs)
            for score in evaluate(rows, values):
                results.append(dict(suite=suite, model=model, **score))
    print(write_table(results, args.output), "paired word checks")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))


if __name__ == "__main__":
    main()
