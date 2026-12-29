#!/usr/bin/env python3
"""Re-run complete, single-image word checks without an edit-count lookup or a word list."""

from argparse import ArgumentParser
import gc
from pathlib import Path

from PIL import Image
import torch

from build_word_recheck import LOCK, PARENT, SUITES
import probe_word_controls as controls
from run_hncd_config import load_config
from score_revisions import word_outputs
from ocr_mech.adapters import context_lines, ctc
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.interventions import word_agreement as policy, word_literal, word_support, word_views
from ocr_mech.metrics.word_repair import differences
from ocr_mech.report.evidence_tables import MODELS, write_table


def roster(bench, suite):
    if suite in SUITES:
        return controls.manifest(bench, suite)
    path = bench / "word_regions" / "extra_form.jsonl"
    spec = read(LOCK)
    if suite != "extra_form" or spec["parent"] != digest(PARENT) or digest(path) != spec["file"]:
        raise ValueError("Different extra inputs")
    return read_rows(path)


def readers(cfg, model, device):
    vlm = context_lines.line_context(cfg["models"][model], cfg["runtime"], device)
    aux = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], device)
    for reader in (vlm, aux):
        if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
            raise ValueError("Expected frozen inference")
    return vlm, aux


def score(rows, items, before=None):
    choices = [policy.decisions(**v) for v in items]
    triggers = [policy.triggers(v["raw"], v["auxiliary"]) for v in items]
    if len(rows) != len(choices) or (before is not None and len(before) != len(rows)):
        raise ValueError("Incomplete word observations")
    tests = [("raw", k) for k in choices[0]]
    tests += [(k, "letter_match") for k in ("gap_once", "pp6", "letter_no_gap")]
    tests += [("gap_once", "word_match"), ("letter_match", "word_match"),
              ("literal_gap", "literal_match")]
    kinds = sorted({r["kind"] for r in rows})
    for kind in ["all", *kinds] if len(kinds) > 1 else ["all"]:
        ids = [i for i, r in enumerate(rows) if kind in ("all", r["kind"])]
        batch = [rows[i] for i in ids]
        data = [choices[i] for i in ids]
        observed = {k + "_reads": sum(triggers[i][k] for i in ids) for k in triggers[0]}
        for key in ("raw", "pp6", "gap_once"):
            observed[key + "_drift"] = (
                sum(choices[i][key] != before[i][key] for i in ids) if before is not None else ""
            )
        for ref, method in tests:
            yield dict(kind=kind, **observed, **differences(batch, data, ref, method))


@torch.inference_mode()
def collect(cfg, args, inputs):
    root = Path(cfg["bench_root"])
    files = [__file__, policy.__file__, word_views.__file__, word_literal.__file__,
             word_support.__file__, ctc.__file__, context_lines.__file__, LOCK]
    pinned = {str(k): digest(k) for k in files}
    prior = args.root / "word-once" / "effects.inputs.json"
    inputs[str(prior)] = digest(prior)
    history = read(prior)["inputs"]
    rows = {s: roster(root, s) for s in (*SUITES, "extra_form")}
    keys = [r["sample_id"] for batch in rows.values() for r in batch]
    if len(set(keys)) != len(keys) or len(keys) != 1748:
        raise ValueError("Missing or repeated input words")
    for model in args.models:
        ctx = aux = None
        spec = dict(
            code=pinned, model=cfg["models"][model], pp6=ctc.REVISION, device=args.device,
            runtime=cfg["runtime"], seed=cfg["seed"], limit=48,
        )
        for suite, batch in rows.items():
            items = []
            for i, row in enumerate(batch, 1):
                key = row["sample_id"]
                path = args.output / suite / model / (key + ".json")
                identity = dict(**spec, sample=key, pixels=row["pixel_sha256"])
                if not args.cached and not path.exists():
                    if ctx is None:
                        ctx, aux = readers(cfg, model, args.device)
                    image = controls.load_image(root, row)
                    save(path, dict(protocol=identity, item=policy.observe(ctx, image, aux)))
                items.append(controls.compare(path, identity))
                inputs[str(path)] = digest(path)
                if i % 100 == 0 or i == len(batch):
                    print(model, suite, i, "of", len(batch), flush=True)
            before = None
            if suite in controls.SUITES:
                old_rows, before = word_outputs(args.root, cfg, model, suite, history, inputs)
                if old_rows != batch:
                    raise ValueError("Word groups changed")
            for record in score(batch, items, before):
                yield dict(model=model, suite=suite, **record)
        del ctx, aux
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/word-agreement"))
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cached", action="store_true")
    p.add_argument("--image", type=Path, help="Read a single word instead of scoring the suite")
    args = p.parse_args()
    if len(set(args.models)) != len(args.models):
        p.error("Repeated model")
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    if args.image:
        if args.cached or len(args.models) != 1:
            p.error("--image needs exactly one model and online inference")
        ctx, reader = readers(cfg, args.models[0], args.device)
        with Image.open(args.image) as f:
            print(policy.transcribe(ctx, f.convert("RGB"), reader))
    else:
        dest = args.output / "effects.csv"
        inputs = {str(args.config): digest(args.config)}
        records = list(collect(cfg, args, inputs))
        print(write_table(records, dest), "word checks")
        save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))
