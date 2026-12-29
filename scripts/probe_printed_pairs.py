#!/usr/bin/env python3
"""Ask whether a one-generation OCR reader follows a single printed substitution on new passages."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import gc
from pathlib import Path

from PIL import Image, ImageFont
import torch

from audit_checked_mini import adjusted
from benchmark_ocr_repair import Paragraph
import benchmark_checked_mini as bench
from probe_repeated_spelling import keep
from probe_spaced_blocks import memo
import read_ocr_repair as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import printed_pairs as scoring
from ocr_mech.report.evidence_tables import MODELS, write_table


LOCK = Path("configs/datasets/printed_pairs.json")
PIN = "5c53c8ba20a4f0ebe903dd9c91824a35ecbc2e5ada194c254f577c1c4746b195"


def roster(args, inputs):
    if digest(LOCK) != PIN:
        raise ValueError("Expected fixed spelling pairs")
    inputs[str(LOCK)] = PIN
    spec = read(LOCK)
    samples = []
    swaps = Counter(a+b for row in spec["records"]
                    for a, b in zip(row["normal"], row["altered"], strict=True) if a != b)
    if len(swaps) != 10 or any(swaps[k[::-1]] != n or n != 2 for k, n in swaps.items()):
        raise ValueError("Unbalanced substitutions")
    for face, stamp in spec["fonts"].items():
        font_path = args.fonts/face
        if digest(font_path) != stamp:
            raise ValueError(f"Expected reference font {face}")
        inputs[str(font_path)] = stamp
        for render, (size, _) in scoring.RENDER.items():
            font = ImageFont.truetype(str(font_path), size*scoring.SCALE)
            for page, record in enumerate(spec["records"]):
                images, box, changed = scoring.render(record, font, render)
                key = f"{page:02d}-{face}-{render}"
                paths = {}
                for tag, image in images.items():
                    path = keep(image, args.output/"images", args.cached)
                    inputs[str(path)] = digest(path)
                    paths[tag] = path
                samples.append(dict(id=key, page=page, face=face, render=render, record=record,
                                    box=list(box), changed=changed, paths=paths))
    if len(samples) != 240 or len({p for s in samples for p in s["paths"].values()}) != 480:
        raise ValueError("Expected 240 distinct pairs")
    design = [dict(s, paths={k: str(p) for k, p in s["paths"].items()}) for s in samples]
    log = args.output/"design.json"
    if not log.exists() and not args.cached:
        save(log, design)
    if read(log) != design:
        raise ValueError("Different paired images")
    inputs[str(log)] = digest(log)
    return samples


def generate(reader, path):
    info = reader.read(path)
    if info["method"] != app.SINGLE or info["pp6_configured"] or info["pp6_forwards"]:
        raise ValueError("Expected one generation with no second reader")
    return dict(raw=info["prior_text"], shape=info["shaped"],
                templates=info["templated"], word_fit=info["pred"])


@torch.inference_mode()
def infer(args, cfg, model, samples, inputs, fixed):
    folder = args.output/model
    settings = dict(runtime=bench.direct.protocol(cfg, model, args.device), scripts=bench.provenance(),
                    common=fixed, reference=scoring.REFERENCE)
    receipt = folder/"settings.json"
    if not receipt.exists() and not args.cached:
        save(receipt, settings)
    if read(receipt) != settings:
        raise ValueError("Different OCR reader or runtime")
    inputs[str(receipt)] = stamp = digest(receipt)
    reader, observations = None, {}
    paths = sorted(p for s in samples for p in s["paths"].values())
    for i, path in enumerate(paths, 1):
        dest = folder/(path.stem+".json")
        identity = dict(settings=stamp, image=digest(path))
        if inputs[str(path)] != identity["image"]:
            raise ValueError("Printed pair changed")
        if not dest.exists() and not args.cached and reader is None:
            reader = app.RepairReader(deepcopy(cfg), model, "paragraph", args.device,
                                      args.fonts/scoring.REFERENCE, single=True)
        observations[path] = memo(dest, identity, lambda: generate(reader, path), args, inputs)
        if i % 40 == 0:
            print(model, i, "of", len(paths), flush=True)
    return {s["id"]: {k: observations[p] for k, p in s["paths"].items()} for s in samples}


class Characters:
    """Only for the controlled ASCII transcript intervention. No VLM or tokenizer prediction."""

    @staticmethod
    def encode(text, **kwargs):
        return list(text.encode("ascii"))

    @staticmethod
    def decode(ids, **kwargs):
        return bytes(ids).decode("ascii")


def supplied(args, samples, inputs, fixed):
    engines, results = {}, {}
    for s in samples:
        engine = s["face"]
        if engine not in engines:
            engines[engine] = Paragraph(args.fonts/engine, Characters(), 512)
    for s in samples:
        for start in scoring.FORMS:
            source = "\n".join(s["record"]["lines"]).format(s["record"][start])
            for form, path in s["paths"].items():
                if inputs[str(path)] != digest(path):
                    raise ValueError("Printed pair changed")
                for font in sorted({s["face"], scoring.REFERENCE}):
                    dest = args.output/"fixed"/start/font/(path.stem+".json")
                    identity = dict(common=fixed, face=font, image=inputs[str(path)], initial=source)

                    def compute():
                        with Image.open(path) as image:
                            out = engines[font].review(image, source)
                        return dict(raw=source, shape=out["shaped"], templates=out["templated"],
                                    word_fit=out["pred"])

                    results[path, start, font] = memo(dest, identity, compute, args, inputs)
    for start in scoring.FORMS:
        for rule in ("times", "matched"):
            records = {}
            for s in samples:
                font = scoring.REFERENCE if rule == "times" else s["face"]
                records[s["id"]] = {k: results[p, start, font] for k, p in s["paths"].items()}
            panel, _ = scoring.summarize(samples, records, start+"_"+rule)
            yield from panel


def run(args):
    files = (args.config, __file__, scoring.__file__, app.__file__, app.rules.__file__,
             app.letters.__file__, app.letters.rules.__file__, app.letters.shape.__file__,
             app.match.__file__, app.match.prior.__file__, app.rules.glyphs.__file__,
             app.letters.shape.geometry.__file__, Path(__file__).with_name("benchmark_ocr_repair.py"))
    inputs = {str(p): digest(p) for p in files}
    samples = roster(args, inputs)
    stamp = bench.direct.fingerprint(inputs)
    if args.plan:
        print(len(samples), "pairs", len({s["page"] for s in samples}), "passages", stamp)
        return
    if args.fixed:
        tables = dict(fixed=list(supplied(args, samples, inputs, stamp)))
    else:
        cfg = load_config(args.config)
        torch.manual_seed(cfg["seed"])
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.set_device(args.device)
        scores, tests = [], []
        for model in MODELS:
            data = infer(args, cfg, model, samples, inputs, stamp)
            stats, group = scoring.summarize(samples, data, model)
            scores.extend(stats)
            tests.extend(group)
            gc.collect()
            if not args.cached and args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        tables = dict(scores=scores, tests=list(adjusted(tests, 12)))
    outputs = {}
    for key, rows in tables.items():
        path = args.output/(key+".csv")
        print(write_table(rows, path), path)
        outputs[key] = digest(path)
    log = "fixed.inputs.json" if args.fixed else "inputs.json"
    save(args.output/log, dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/evidence/printed-pairs"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fixed", action="store_true", help="Use two controlled transcriptions on the CPU")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--plan", action="store_true")
    run(p.parse_args())
