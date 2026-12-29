#!/usr/bin/env python3
"""Transfer the visual/token boundary interaction to unlabeled, self-proposed edits."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

import probe_word_controls as controls
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data import word_cuts as design
from ocr_mech.interventions import aligned_words, word_check, word_repair, word_views, word_vote
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table
from ocr_mech.tracing import word_cuts


def sources(cfg, root, suite, model, rows, inputs):
    """Check only this model's earlier reads. No other reader participates."""
    tag = root / "inputs.json"
    inputs[str(tag)] = digest(tag)
    pinned = read(tag)
    common = dict(
        seed=cfg["seed"],
        runtime=cfg["runtime"],
        roster=digest(controls.LOCK),
        driver=digest(controls.__file__),
        model=cfg["models"][model],
        code=[digest(m.__file__) for m in (word_repair, word_views, word_vote)],
    )
    device = None
    for row in rows:
        key = row["sample_id"]
        path = root / suite / model / (key + ".json")
        inputs[str(path)] = digest(path)
        if pinned.get(str(path)) != inputs[str(path)]:
            raise ValueError(f"Unverified word read {path}")
        obj = read(path)
        device = device or obj["protocol"]["device"]
        expected = dict(common, device=device, id=key, pixel=row["pixel_sha256"])
        if obj["protocol"] != expected:
            raise ValueError(f"Changed word record {path}")
        yield obj["item"], inputs[str(path)], device


def combine(reads, record):
    base = word_repair.choices(reads)
    out = {k: base[k] for k in ("raw", "gap", "case_gap", "separated", "confirmed")}
    out.update(aligned_words.decide(reads, record))
    for k in ("aligned_local", "displaced_local", "literal_local", "space_local", "outer_local"):
        out[k + "_confirmed"] = out[k] if out[k] == out["confirmed"] else out["raw"]
    return out


def summarize(rows, decisions):
    if not rows or len(rows) != len(decisions) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Need all original word IDs")
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        ix = [i for i, r in enumerate(rows) if kind == "all" or kind == r["kind"]]
        subset, outputs = [rows[i] for i in ix], [decisions[i] for i in ix]
        eligible = sum(o["raw"] != o["propose"] for o in outputs)
        located = sum(o["raw"] != o["located"] for o in outputs)
        for method in outputs[0]:
            refs = ["raw"]
            if method == "aligned_local":
                refs += [
                    "located",
                    "confirmed",
                    "displaced_local",
                    "space_local",
                    "literal_local",
                    "outer_local",
                    "aligned_both",
                    "aligned_odds",
                ]
            for ref in refs:
                yield dict(
                    kind=kind,
                    eligible=eligible,
                    located=located,
                    **differences(subset, outputs, ref, method),
                )


def evaluate(cfg, args, model, inputs):
    components = (aligned_words, word_check, word_cuts, design)
    identity = dict(
        device=args.device,
        driver=digest(__file__),
        implementation=[digest(m.__file__) for m in components],
    )
    ctx = None
    bench = Path(cfg["bench_root"])
    for suite in args.suites:
        rows = controls.manifest(bench, suite)
        cache = sources(cfg, args.root, suite, model, rows, inputs)
        decisions = []
        n = 0
        for row, (obs, sha, source_device) in zip(rows, cache, strict=True):
            pair = aligned_words.proposal(obs)
            result = None
            if pair:
                if source_device != args.device:
                    raise ValueError("Expected same device for proposals and controls")
                name = row["sample_id"] + ".json"
                path = args.output / suite / model / name
                spec = dict(identity, original=sha, words=list(pair))
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
                        if ctx.model.training or any(
                            p.requires_grad for p in ctx.model.parameters()
                        ):
                            raise ValueError("Frozen evaluation only")
                    image = controls.load_image(bench, row)
                    save(path, dict(protocol=spec, item=aligned_words.observe(ctx, image, pair)))
                inputs[str(path)] = digest(path)
                result = controls.compare(path, spec)
                n += 1
            decisions.append(combine(obs, result))
        print(model, suite, n, "of", len(rows), flush=True)
        for record in summarize(rows, decisions):
            yield dict(model=model, suite=suite, **record)
    del ctx
    gc.collect()
    if args.device.startswith("cuda") and not args.cached:
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence/word-control"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--suites", nargs="+", choices=controls.SUITES, default=controls.SUITES)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {"driver": digest(__file__)}
    scores = (r for model in args.models for r in evaluate(cfg, args, model, inputs))
    out = args.output / "effects.csv"
    print(write_table(scores, out), "word comparisons")
    save(out.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(out)))


if __name__ == "__main__":
    main()
