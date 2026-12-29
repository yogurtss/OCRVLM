#!/usr/bin/env python3
"""Check the image-only reader against matrix observations, including rejected proposals."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import gc
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch

from probe_block_check import BlockProbe
from probe_word_controls import manifest
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_revisions import word_outputs
from ocr_mech.config import digest, read, save
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.experiments import frozen_inference
from ocr_mech.interventions import revised_review, scope_review, word_length
from ocr_mech.report.evidence_tables import MODELS, write_table


@dataclass(frozen=True)
class Case:
    key: str
    image: Path
    pixels: str
    origin: str
    expected: str

    @property
    def rank(self):
        return sha256(("20261227/" + self.key).encode()).hexdigest()


def select(cases):
    """One changed and one unchanged request per source when both kinds are available."""
    rows = sorted(cases, key=lambda c: c.rank)
    if not rows or len({x.key for x in rows}) != len(rows):
        raise ValueError("Need a nonempty, unique request list")
    second = next((c for c in rows if (c.expected != c.origin) !=
                   (rows[0].expected != rows[0].origin)), None)
    return [rows[0], second] if second else rows[:2]


def _words(root, cfg, name, inputs, policy):
    bench = Path(cfg["bench_root"])
    if policy == "revised":
        stamp = root / "word-once" / "effects.inputs.json"
        inputs[str(stamp)] = digest(stamp)
        pinned = read(stamp)["inputs"]
        for suite in ("controls", "siblings"):
            rows, choices = word_outputs(root, cfg, name, suite, pinned, inputs)
            for row, value in zip(rows, choices, strict=True):
                yield suite, row, value
        return
    previous = root / "word-control"
    hashes = previous / "inputs.json"
    archive = read(hashes)
    inputs[str(hashes)] = digest(hashes)
    for suite in ("controls", "siblings"):
        for row in manifest(bench, suite):
            path = previous / suite / name / (row["sample_id"] + ".json")
            if digest(path) != archive.get(str(path)):
                raise ValueError("Changed source reading")
            stored = read(path)
            if stored["protocol"]["pixel"] != row["pixel_sha256"]:
                raise ValueError("Word pixels changed")
            yield suite, row, word_length.choices(stored["item"])


def collect(args, cfg, name, inputs):
    """Construct expected readings only from the actual earlier runs. Never score accuracy."""
    bench = Path(cfg["bench_root"])
    grouped = defaultdict(list)
    word = revised_review.resolve("word", args.policy)
    for suite, row, choices in _words(args.root, cfg, name, inputs, args.policy):
        grouped["word", suite].append(Case(
            row["sample_id"], bench / row["image"], row["pixel_sha256"], choices["raw"],
            choices[word],
        ))
    probe = None
    if args.policy == "revised":
        params = SimpleNamespace(
            matrix=args.root / "docs", device=args.device, cached=True,
            cache=args.root / "paragraph-rows", words=args.root / "block-words",
        )
        probe = BlockProbe(params, cfg, name, inputs)
        probe.check(["public_test", "screen_check"])
    for folder, suite in (
        ("grid", "hwdb_grid"), ("grid", "vis_grid"),
        ("docs", "public_test"), ("docs", "screen_check"),
    ):
        root = args.root / folder
        run = read(root / suite / name / "run.json")
        if (run["model"], run["runtime"], run["seed"]) != (
            cfg["models"][name], cfg["runtime"], cfg["seed"]
        ):
            raise ValueError("Matrix compared with different model or settings")
        rows, outputs = matrix_data(root, name, [suite], bench, inputs)
        for row in rows:
            scope = row["task"]
            if scope == "text":
                scope = "line" if folder == "grid" else "paragraph"
            if suite == "screen_check" and scope != "paragraph":
                continue
            key = row["sample_id"]
            image = bench / row["image"]
            baseline = outputs["baseline"][key]
            if scope == "line":
                chosen = outputs[revised_review.resolve(scope, args.policy)][key]["pred"]
            else:
                second = outputs["document_evidence"][key]
                if scope == "table":
                    chosen, _ = scope_review.preserve_table(baseline, second)
                elif scope == "formula":
                    chosen = scope_review.formula(baseline, second)
                elif scope == "paragraph" and probe is not None:
                    chosen = probe.process(row, outputs)[0]["block_check"]
                elif scope == "paragraph":
                    with Image.open(image) as f:
                        chosen, _ = scope_review.paragraph(
                            f.convert("RGB"), baseline, second,
                            outputs["paragraph_coverage"][key], outputs["printed_agreement"][key],
                        )
                else:
                    raise ValueError(f"Unknown region {scope}")
            grouped[scope, suite].append(Case(
                key, image, row["pixel_sha256"], baseline["pred"], chosen
            ))
    if len(grouped) != 8 or {k[0] for k in grouped} != set(scope_review.METHODS):
        raise ValueError("Missing a scope or comparison source")
    return {k: select(rows) for k, rows in grouped.items()}


def check(reader, case, policy="review"):
    with Image.open(case.image) as f:
        if pixel_hash(f) != case.pixels:
            raise ValueError("Request image changed")
    result = reader.read(case.image)
    scope = result["scope"]
    if result["method"] != revised_review.resolve(scope, policy) or result["requested"] != policy:
        raise ValueError("Different deployed method")
    auxiliary = scope in {"line", "paragraph"} or (policy == "revised" and scope == "word")
    if result["pp6_configured"] != auxiliary:
        raise ValueError("Unexpected extra reader")
    return dict(
        expected_change=int(case.expected != case.origin),
        matching=int(result["pred"] == case.expected),
        matching_original=int(result["original"] == case.origin) if "original" in result else None,
        pp6_forwards=result["pp6_forwards"],
    )


def dependencies():
    return {str(p): digest(p) for p in (
        __file__, frozen_inference.__file__, scope_review.__file__, revised_review.__file__,
        word_length.__file__, Path(__file__).with_name("score_revisions.py"),
        Path(__file__).with_name("probe_block_check.py"),
    )}


def verify(args):
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = dependencies()
    rows = []
    for name in args.models:
        cases = collect(args, cfg, name, inputs)
        for scope in scope_review.METHODS:
            reader = frozen_inference.FrozenReader(cfg, name, scope, args.policy, args.device)
            for (kind, suite), requests in cases.items():
                if kind != scope:
                    continue
                data = [check(reader, case, args.policy) for case in requests]
                for case, details in zip(requests, data, strict=True):
                    inputs[name + "/" + case.key] = dict(pixel=case.pixels, **details)
                rows.append(dict(
                    scope=scope, model=name, policy=args.policy, method=reader.method, device=args.device,
                    suite=suite, n=len(data),
                    expected_changes=sum(r["expected_change"] for r in data),
                    matched=sum(r["matching"] for r in data),
                    original_available=sum(r["matching_original"] is not None for r in data),
                    original_matched=sum(r["matching_original"] or 0 for r in data),
                    pp6_forwards=sum(r["pp6_forwards"] for r in data),
                ))
                print(rows[-1], flush=True)
            del reader
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    print(write_table(rows, args.output), "groups")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output_sha256=digest(args.output)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--policy", choices=("review", "revised"), default="review")
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    verify(args)
