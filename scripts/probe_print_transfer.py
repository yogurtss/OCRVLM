#!/usr/bin/env python3
"""Record spelling and page-level errors in a held set of words, contexts and typefaces."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageFont
import torch

from audit_checked_mini import adjusted
import benchmark_registered_mini as bench
from probe_repeated_spelling import keep
from probe_spaced_blocks import memo
import read_print_support as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import print_transfer as study
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/print_transfer.json")
PIN = "79107adcea02401b8128f196c1676dce254e8777151866d024c0d89b0f933078"


def roster(args, inputs):
    if digest(LOCK) != PIN:
        raise ValueError("Different transfer cases")
    spec = read(LOCK)
    inputs[str(LOCK)] = PIN
    seen = Counter()
    samples = []
    for face, sha in spec["fonts"].items():
        path = args.fonts/face
        if digest(path) != sha:
            raise ValueError("Different rendering font")
        inputs[str(path)] = sha
        font = ImageFont.truetype(str(path), study.POINTS*study.pair.SCALE)
        for i, r in enumerate(spec["records"]):
            x, = [a+b for a, b in zip(r["normal"], r["altered"], strict=True) if a != b]
            seen[face, x] += 1
            pages, pitch, spans = study.render(r, font)
            labels = {k: {} for k in study.FORMS}
            for (k, m), page in pages.items():
                p = keep(page, args.output/"images", bool(args.model) or args.cached)
                inputs[str(p)] = digest(p)
                labels[k][m] = str(p)
            samples.append(dict(page=i, face=face, record=r, pitch=pitch, spans=spans, paths=labels))
    all_paths = [p for r in samples for paths in r["paths"].values() for p in paths.values()]
    if (len(samples) != 48 or len(set(all_paths)) != 576 or len(seen) != 24 or set(seen.values()) != {2}
            or any((f, x[::-1]) not in seen for f, x in seen)):
        raise ValueError("Missing or duplicated words or images")
    manifest = args.output/"design.json"
    if args.plan and not manifest.exists():
        save(manifest, samples)
    if read(manifest) != samples:
        raise ValueError("Unexpected case assignment")
    inputs[str(manifest)] = digest(manifest)
    return samples


@torch.inference_mode()
def generate(reader, path):
    output = reader.read(path)
    if output["pp6_configured"] or output["pp6_forwards"] or output["method"] != "support_single":
        raise ValueError("Expected one frozen reader without PP6")
    # Only repeat input preparation, using the same adapter. No additional generation.
    core = reader
    while not hasattr(core, "decoder"):
        core = core.reader
    with Image.open(path) as image:
        batch = core.decoder.adapter.prepare(image.convert("RGB"), dict(task="text", sample_id="crop"))
    texts = dict(raw=output["prior_text"], residual=output["residual_text"], support=output["pred"])
    return dict(texts=texts, grid=batch["image_grid_thw"][0].tolist(), pp6=output["pp6_forwards"])


def record(args, cfg, design, inputs, model):
    folder = args.output/model
    shared = bench.provenance(args)
    shared.update({str(p): digest(p) for p in [__file__, app.__file__, app.rules.__file__,
                                              study.__file__, study.pair.__file__,
                                              app.prior.__file__, app.prior.rules.__file__]})
    # The rendering fonts are never passed to the reader.
    runtime = bench.bench.direct.protocol(cfg, model, args.device)
    settings = dict(code=shared, runtime=runtime, fonts=[str(args.font), str(args.alternative)])
    note = folder/"settings.json"
    if not args.cached and not note.exists():
        save(note, settings)
    if read(note) != settings:
        raise ValueError("Different inference configuration")
    inputs[str(note)] = stamp = digest(note)
    inputs.update(shared)
    results = {}
    engine = None
    paths = sorted(p for sample in design for group in sample["paths"].values() for p in group.values())
    for i, name in enumerate(paths, 1):
        path = Path(name)
        output = folder/(path.stem+".json")
        identity = dict(config=stamp, image=inputs[name])
        if not args.cached and not output.exists() and engine is None:
            engine = app.SupportReader(deepcopy(cfg), model, "paragraph", args.device,
                                        args.font, args.alternative, single=True)
        results[name] = memo(output, identity, lambda: generate(engine, path), args, inputs)
        if i % 25 == 0 or i == len(paths):
            print(model, i, "of", len(paths), flush=True)
    return study.summarize(design, results, model)


def run(args):
    if not args.plan and not args.cached and not args.model:
        raise ValueError("Select a model for live transcription or --cached to score all")
    inputs = {}
    design = roster(args, inputs)
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    selected = [args.model] if args.model else list(MODELS)
    if args.plan:
        for model in selected:
            stamp = dict(runtime=bench.bench.direct.protocol(cfg, model, args.device), code=bench.provenance(args))
            print(model, bench.bench.direct.fingerprint(stamp), len(design), "word/font combinations")
        return
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    summaries, swaps, tests = [], [], []
    for model in selected:
        summary, crossed, within = record(args, cfg, design, inputs, model)
        summaries.extend(summary)
        swaps.extend(crossed)
        tests.extend(within)
    if args.model:
        print("Complete", args.model, len(summaries), "summary rows")
        return
    outputs = {}
    for key, rows in [("scores", summaries), ("swaps", swaps), ("tests", list(adjusted(tests, 36)))]:
        path = args.output/(key+".csv")
        print(write_table(rows, path), path)
        outputs[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--fonts", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/print-transfer"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(cli.parse_args())
