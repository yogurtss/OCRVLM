#!/usr/bin/env python3
"""Measure transcription of a fixed line when the visible surroundings change."""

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
import read_word_residual as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import print_context as study
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/print_context.json")
PIN = "dd1176131a92fd40c33ec667a61d115528db6ea08493049b4dd7e948caaea0a6"


def roster(args, sources):
    if digest(LOCK) != PIN:
        raise ValueError("The list of surrounding texts has changed")
    spec = read(LOCK)
    sources[str(LOCK)] = PIN
    files = {f.name: f for f in [args.font, args.unseen]}
    if files.keys() != spec["fonts"].keys():
        raise ValueError("Supply the two rendering fonts")
    for name, path in files.items():
        if digest(path) != spec["fonts"][name]:
            raise ValueError("Unexpected fonts")
        sources[str(path)] = digest(path)
    samples = []
    counts = Counter()
    for i, row in enumerate(spec["records"]):
        study.check(row)
        delta, = [a+b for a, b in zip(row["normal"], row["altered"], strict=True) if a != b]
        counts[row["face"], delta] += 1
        for size in study.SIZES:
            font = ImageFont.truetype(str(files[row["face"]]), size*study.paired.SCALE)
            images, pitch, span = study.render(row, font, size)
            diff = study.verify(images, pitch, span)
            for mode in study.CONDITIONS:
                paths = {}
                for form in study.paired.FORMS:
                    path = keep(images[mode, form], args.output/"images", args.cached or bool(args.model))
                    paths[form] = str(path)
                    sources[str(path)] = digest(path)
                samples.append(dict(page=i, size=size, mode=mode, pitch=pitch, span=list(span),
                                    paths=paths, record=row, changed=diff))
    all_pairs = {(face, d) for face in files for _, d in counts}
    if (len(counts) != 24 or counts.keys() != all_pairs or set(counts.values()) != {1}
            or not all((f, d[::-1]) in counts for f, d in counts)
            or len(samples) != 240 or len({p for s in samples for p in s["paths"].values()}) != 480):
        raise ValueError("Missing, duplicated, or unbalanced words")
    path = args.output/"design.json"
    if args.plan and not path.exists():
        save(path, samples)
    if read(path) != samples:
        raise ValueError("Unexpected test assignment")
    sources[str(path)] = digest(path)
    return samples


@torch.inference_mode()
def generate(reader, path):
    output = reader.read(path)
    if output["pp6_configured"] or output["pp6_forwards"] or output["method"] != "residual_single":
        raise ValueError("Expected one frozen reader without PP6")
    # Only repeat input preparation, using the same adapter. No additional generation.
    core = reader
    while not hasattr(core, "decoder"):
        core = core.reader
    with Image.open(path) as image:
        batch = core.decoder.adapter.prepare(image.convert("RGB"), dict(task="text", sample_id="crop"))
    texts = dict(raw=output["prior_text"], word_fit=output["word_fit"], advance=output["before_registration"],
                 registered=output["registered_text"], residual=output["pred"])
    return dict(texts=texts, grid=batch["image_grid_thw"][0].tolist(), pp6=output["pp6_forwards"])


def record(args, cfg, design, inputs, model):
    folder = args.output/model
    shared = bench.provenance(args)
    shared.update({str(p): digest(p) for p in [__file__, app.__file__, app.rules.__file__,
                                              study.__file__, study.paired.__file__]})
    # The unseen typeface is used only to render images, never to instantiate a reader.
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
    paths = sorted(p for sample in design for p in sample["paths"].values())
    for i, name in enumerate(paths, 1):
        path = Path(name)
        output = folder/(path.stem+".json")
        identity = dict(config=stamp, image=inputs[name])
        if not args.cached and not output.exists() and engine is None:
            engine = app.ResidualReader(deepcopy(cfg), model, "paragraph", args.device,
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
            print(model, bench.bench.direct.fingerprint(stamp), len(design), "pairs")
        return
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    summaries, tests = [], []
    for model in selected:
        summary, within = record(args, cfg, design, inputs, model)
        summaries.extend(summary)
        tests.extend(within)
    if args.model:
        print("Complete", args.model, len(summaries), "summary rows")
        return
    outputs = {}
    for key, rows in [("scores", summaries), ("tests", list(adjusted(tests, 27)))]:
        path = args.output/(key+".csv")
        print(write_table(rows, path), path)
        outputs[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--unseen", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/print-context"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", choices=MODELS)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cached", action="store_true")
    run(cli.parse_args())
