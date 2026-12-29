#!/usr/bin/env python3
"""Pair historical decoders on real, cached predictions. Never use this for server timing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_public_history import FILES
from run_hncd_config import load_config
from score_public_mini import caption_controls, view_controls

from ocr_mech.config import digest, read, save
from ocr_mech.data.omnidoc16 import document_id
from ocr_mech.data.server import read_rows, write_rows
from ocr_mech.interventions.selective import layout_prior
from ocr_mech.metrics.public_mini import PRIMARY, summarize


def collect(root, legacy, name, max_tokens):
    rows = []
    preds = defaultdict(dict)
    hashes = {}
    for suite, file in FILES.items():
        if suite == "cf_lock":
            continue
        source = root / file
        hashes[file] = digest(source)
        batch = read_rows(source)
        for r in batch:
            if r["source"] not in (
                "omnidocbench_block",
                "omnidoc_real_plain",
                "real5_omnidocbench_block",
                "viscgec",
            ):
                continue
            if r["source"] != "viscgec":
                r["group_id"] = document_id(r["group_id"])
            rows.append(dict(r, archive=suite))
        for m in [
            "baseline",
            "hncd_v2_lex",
            "oacd_mean",
            "ds_dcd",
            "ds_dcd_plus",
            "bvce",
            "bvce_c3e",
        ]:
            path = legacy / suite / name / (m + ".jsonl")
            if not path.exists() and m == "ds_dcd" and suite == "virgin_lock_v2":
                continue
            records = read_rows(path)
            ids = {r["sample_id"] for r in records}
            if ids != {r["sample_id"] for r in batch} or ids & preds[m].keys():
                raise ValueError(f"ID mismatch in {path}")
            hashes[f"{suite}/{m}"] = digest(path)
            for q in records:
                q["at_limit"] = q["n_tokens"] >= max_tokens[q["task"]]
                preds[m][q["sample_id"]] = q
    return rows, preds, hashes


def replay(rows, base, cfg, key, root, dest, fingerprint, device, run, name="selective"):
    """The old cache contains no generated IDs. Re-tokenize unchanged text symmetrically."""
    from ocr_mech.experiments.matrix import checkpoint, plan

    plan(cfg, [key], [name])
    spec = cfg["models"][key]
    provenance = dict(
        model=spec,
        seed=cfg["seed"],
        methods=cfg["methods"][name],
        runtime=cfg["runtime"],
        source=fingerprint,
        tokenization="reencoded",
    )
    config = dest / "replay.json"
    path = dest / "replay.jsonl"
    if run:
        import torch

        from ocr_mech.experiments.benchmark import Decoder

        torch.manual_seed(cfg["seed"])
        part = dest / "partial.jsonl"
        lock = dest / "partial-config.json"
        if lock.exists() and read(lock) != provenance:
            raise ValueError(f"Partial run changed in {dest}. Use a new --output.")
        if not lock.exists() and part.exists():
            raise ValueError(f"Unknown partial provenance in {dest}")
        save(lock, provenance)
        done = checkpoint(part, rows)
        decoder = None
        with part.open("a", encoding="utf8") as f:
            for i, row in enumerate(rows):
                sid = row["sample_id"]
                if sid in done:
                    continue
                if decoder is None:
                    decoder = Decoder(cfg, spec, device)
                cached = base[sid].copy()
                cached["token_ids"] = decoder.adapter.tok.encode(
                    cached["pred"], add_special_tokens=False
                )
                prediction = decoder.predict(root / row["image"], row, name, {"baseline": cached})
                print(
                    json.dumps(prediction, ensure_ascii=False, allow_nan=False), file=f, flush=True
                )
                if (i + 1) % 25 == 0:
                    print(key, name, i + 1, flush=True)
        outputs = checkpoint(part, rows, complete=True)
        write_rows(path, (outputs[r["sample_id"]] for r in rows))
        save(config, dict(**provenance, output_sha256=digest(path)))
    cached = read(config)
    if cached.pop("output_sha256") != digest(path) or cached != provenance:
        raise ValueError(f"Prediction provenance changed in {dest}")
    items = {r["sample_id"]: r for r in read_rows(path)}
    if items.keys() != {r["sample_id"] for r in rows}:
        raise ValueError("Different replay sample IDs")
    return items


def summarize_all(rows, preds, key):
    buckets = defaultdict(list)
    for row in rows:
        source = row["source"]
        domain = (
            "Real5"
            if source.startswith("real5")
            else ("VisCGEC" if source == "viscgec" else "Omni")
        )
        buckets[domain, row["task"]].append(row)
    for (domain, task), batch in sorted(buckets.items()):
        for name, items in preds.items():
            matched = [r for r in batch if r["sample_id"] in items]
            if not matched:
                continue
            result = summarize(matched, preds["baseline"], items)
            for metric in [
                PRIMARY[task],
                "exact",
                "content_CER",
                "TEDS-S",
                "body_token_error",
                "digits_exact",
            ]:
                m = result["metrics"].get(metric)
                if m is None:
                    continue
                if metric == PRIMARY[task]:
                    print(
                        key,
                        domain,
                        task,
                        name,
                        len(matched),
                        round(m["method"], 6),
                        m["wins"],
                        m["losses"],
                        flush=True,
                    )
                yield dict(
                    model=key,
                    dataset=domain,
                    task=task,
                    method=name,
                    metric=metric,
                    n=len(matched),
                    total=len(batch),
                    groups=result["groups"],
                    changes=result["changes"],
                    baseline=m["baseline"],
                    method_value=m["method"],
                    delta=m["delta"],
                    lo=m["ci95"][0],
                    hi=m["ci95"][1],
                    wins=m["wins"],
                    losses=m["losses"],
                    baseline_exact=result["baseline_exact"],
                    rescues=result["wrong_to_correct"],
                    harmed=result["correct_to_wrong"],
                    harmed_groups=result["groups_harmed"],
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models", nargs="+", choices=["paddle18", "paddle16"], default=["paddle18", "paddle16"]
    )
    p.add_argument("--legacy", type=Path, default=ROOT / "runs/ds_dcd_lockbox")
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--output", type=Path, default=ROOT / "runs/tri_audit/history")
    p.add_argument("--replay", choices=["skip", "run", "read"], default="skip")
    p.add_argument(
        "--span",
        choices=["skip", "run", "read"],
        default="skip",
        help="Replay the frozen span policy with and without the single-line check.",
    )
    p.add_argument(
        "--views",
        choices=["skip", "run", "read"],
        default="skip",
        help="Compare a second view on the archived digital and photographed blocks.",
    )
    p.add_argument(
        "--regional",
        choices=["skip", "run", "read"],
        default="skip",
        help="Replay caption readers on cached table predictions only.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--document",
        choices=["skip", "run", "read"],
        default="skip",
        help="Run or read cover_lines on archived blocks and combine with --views for document_fusion",
    )
    args = p.parse_args()
    if args.document != "skip" and args.views == "skip":
        p.error("--document requires --views run or --views read")
    cfg = load_config(args.config)
    root = Path(cfg["bench_root"])
    args.output.mkdir(parents=True, exist_ok=True)
    all_results = []
    for key in args.models:
        name = {"paddle18": "paddleocr_vl18", "paddle16": "paddleocr_vl16"}[key]
        rows, preds, hashes = collect(root, args.legacy, name, cfg["runtime"]["max_new_tokens"])
        for method, action in [
            ("span_fusion", args.span),
            ("span_lines", args.span),
            ("view_fusion", args.views),
            ("cover_lines", args.document),
        ]:
            if action == "skip":
                continue
            subset = [r for r in rows if r["source"] != "viscgec"]
            preds[method] = replay(
                subset,
                preds["baseline"],
                cfg,
                key,
                root,
                args.output / key / method,
                hashes,
                args.device,
                action == "run",
                method,
            )
            if method == "view_fusion":
                preds.update(
                    view_controls(
                        preds["baseline"], preds[method], cfg["methods"][method]["margin"]
                    )
                )
        if args.document != "skip":
            from ocr_mech.interventions.document_fusion import from_components
            from ocr_mech.interventions.table_caption import protect_headers

            preds["document_fusion"] = from_components(
                root,
                subset,
                preds["baseline"],
                preds["cover_lines"],
                preds["view_fusion"],
                cfg["methods"]["cover_lines"],
                cfg["methods"]["view_fusion"],
                cfg["optional_methods"]["document_fusion"],
            )
            preds["document_fusion_frame"] = protect_headers(
                root, subset, preds["baseline"], preds["document_fusion"]
            )
        if args.replay != "skip":
            preds["selective_reencoded"] = replay(
                rows,
                preds["baseline"],
                cfg,
                key,
                root,
                args.output / key,
                hashes,
                args.device,
                args.replay == "run",
            )
        if args.regional != "skip":
            for name in ("regional", "regional_ctc"):
                preds[name] = replay(
                    [r for r in rows if r["task"] == "table"],
                    preds["baseline"],
                    cfg,
                    key,
                    root,
                    args.output / key / name,
                    hashes,
                    args.device,
                    args.regional == "run",
                    name,
                )
            preds.update(caption_controls(preds["baseline"], preds["regional"]))
        for original, label in [
            ("baseline", "format_only"),
            ("selective_reencoded", "selective_style"),
            ("regional", "regional_style"),
        ]:
            if original not in preds:
                continue
            preds[label] = {
                k: dict(r, pred=layout_prior(r["task"], r["pred"]))
                for k, r in preds[original].items()
            }
        all_results.extend(summarize_all(rows, preds, key))
    with (args.output / "summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_results[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(all_results)


if __name__ == "__main__":
    main()
