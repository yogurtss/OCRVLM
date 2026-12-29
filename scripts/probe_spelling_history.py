#!/usr/bin/env python3
"""Cross the first written word, first printed word, and second printed word independently."""

from argparse import ArgumentParser
from collections import Counter
import gc
from hashlib import sha256
from pathlib import Path
import string

from PIL import Image
import torch
from transformers import AutoTokenizer

import benchmark_frozen_mini as direct
import probe_repeated_spelling as repeated
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import repeated_spelling, spelling_history
from ocr_mech.report.evidence_tables import MODELS, write_table
import trace_spelling_history as trace


def anchor(text, sample):
    """Use the original image only. Keep the words immediately before and between two slots."""
    words = repeated_spelling.forms(sample["span"])
    row = repeated_spelling.align(text, words, sample["anchors"])
    return row["outside"]


def assemble(sample, texts):
    """One shared scaffold per page for all four variants and three frozen models."""
    for name, text in texts:
        match = anchor(text, sample)
        if match is not None:
            before, bridge, after = match
            if bridge.strip():
                return dict(source=name, before=before, bridge=bridge, tail=after)
    return None


def carriers(root, samples, files):
    """Read only the original transcription and reject modified checkpoints."""
    receipt = root / "inputs.json"
    files[str(receipt)] = digest(receipt)
    known = read(receipt)["inputs"]
    design = root / "design.json"
    if known[str(design)] != files[str(design)]:
        raise ValueError("Different four-view design")
    for sample in samples:
        path = sample["paths"][sample["original"]]
        readings = {}
        for model in MODELS:
            file = root / model / (path.stem + ".json")
            files[str(file)] = digest(file)
            item = read(file)
            if (known[str(file)] != files[str(file)] or item["identity"]["image"] != digest(path)
                    or direct.fingerprint(item["result"]) != item["digest"]):
                raise ValueError("Original transcription mismatch")
            readings[model] = item["result"]
        pool = [("pp6", readings[MODELS[0]]["pp6_lines"])]
        pool.extend((k, readings[k]["original"]) for k in MODELS)
        yield sample, assemble(sample, pool)


def ids(tok, text):
    tokens = tok.encode(text, add_special_tokens=False)
    if tok.decode(tokens, skip_special_tokens=True) != text:
        raise ValueError("Text cannot be re-encoded exactly")
    return tokens


def decision(tok, left, forms, tail):
    """Score to the end of the word and check token stability with the continuation."""
    paths = {k: ids(tok, left + w) for k, w in forms.items()}
    common = next((i for i, (x, o) in enumerate(zip(paths["X"], paths["O"])) if x != o), None)
    if common is None:
        raise ValueError("First disagreement missing")
    prefix = left.rstrip()
    free = ids(tok, prefix)
    stable = all(ids(tok, left + w + tail)[:len(paths[k])] == paths[k] for k, w in forms.items())
    return dict(left=prefix, free=free, common=paths["X"][:common],
                suffix={k: v[common:] for k, v in paths.items()},
                stable=stable, prefix_match=paths["X"][:min(common, len(free))] == free)


def compatible(reference, contrast):
    """Every token from the end of the first mention to the decision query must stay aligned."""
    a, b = reference["common"], contrast["common"]
    return (len(a) == len(b) and a != b and a[-1] == b[-1] and
            reference["suffix"] == contrast["suffix"] and
            len(reference["free"]) == len(contrast["free"]))


def control(tok, s, words, frame, target):
    """At the selfsame letter try a third glyph, selected by tokens and never by logit values."""
    a, b = words["X"], words["O"]
    i = next(i for i, v in enumerate(a) if b[i] != v)
    letters = string.ascii_lowercase if a[i].islower() else string.ascii_uppercase
    opts = []
    before, bridge = frame["before"], frame["bridge"]
    original = ids(tok, before+a)
    for value in letters:
        if value in (a[i], b[i]):
            continue
        word = a[:i]+value+a[i+1:]
        if word in frame["before"] + " " + frame["bridge"] + " " + frame["tail"]:
            continue
        trial = decision(tok, before+word+bridge, words, frame["tail"])
        other = ids(tok, before+word)
        if not compatible(target, trial) or len(other) != len(original):
            continue
        # Retokenizing the suffix should not let a changed token escape the first word.
        x, t = target["common"], trial["common"]
        if x[:len(original)] != original or t[:len(other)] != other or x[len(original):] != t[len(other):]:
            continue
        slots = [i for i, (m, n) in enumerate(zip(x, t, strict=True)) if m != n]
        if not slots or slots[-1] >= len(target["free"]) - 1:
            continue
        if (not target["prefix_match"] or not trial["prefix_match"] or
                trial["free"][len(other):] != target["free"][len(original):]):
            continue
        distance = len(slots)
        key = sha256((s["key"] + word).encode("ascii")).digest()
        opts.append((distance, key, word, trial))
    if not opts:
        return None
    _, _, word, trial = min(opts)
    return dict(trial, control=word)


def plan(tok, sample, frame):
    if frame is None:
        return None
    words = repeated_spelling.forms(sample["span"])
    before, bridge = frame["before"], frame["bridge"]
    first = decision(tok, before, words, bridge + words["O"] + frame["tail"])
    first["stable"] &= decision(tok, before, words, bridge + words["X"] + frame["tail"])["stable"]
    later = {k: decision(tok, before+w+bridge, words, frame["tail"]) for k, w in words.items()}
    alternative = control(tok, sample, words, frame, later["X"])
    matched = {}
    if alternative:
        later["T"] = alternative
        options = dict(X=words["X"], O=alternative["control"])
        matched = {k: decision(tok, before+w+bridge, options, frame["tail"])
                   for k, w in (("X", options["X"]), ("T", options["O"]))}
    if any(not d["free"] or len(d["free"]) >= 512 for d in later.values()):
        raise ValueError("Need a nonempty second prefix within the original budget")
    return dict(source=frame["source"], forms=words, first=first, later=later, matched=matched)


def run_model(args, cfg, model, frames, files):
    version = dict(
        reader=direct.protocol(cfg, model, args.device),
        scripts=[digest(m.__file__) for m in (trace, repeated, repeated_spelling, trace.routes)],
        driver=digest(__file__),
    )
    folder = args.output / model
    path = folder / "settings.json"
    if not path.exists() and not (args.plan or args.cached):
        save(path, version)
    if not args.plan:
        if read(path) != version:
            raise ValueError("Changed model protocol")
        files[str(path)] = digest(path)
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    records, summary, net = {}, Counter(), None
    for j, (sample, frame) in enumerate(frames):
        key = sample["key"]
        experiment = plan(tok, sample, frame)
        readings = {}
        records[key] = experiment, readings
        if experiment is None:
            summary["missing"] += 1
            continue
        summary["available"] += 1
        summary["matched"] += int("T" in experiment["later"])
        if args.plan:
            continue
        for case, crop in sample["paths"].items():
            dest = folder / f"{j:02d}-{case}.json"
            image = files[str(crop)]
            if digest(crop) != image:
                raise ValueError("Image changed during measurement")
            ident = dict(sample=key, case=case, image=image, settings=files[str(path)],
                         plan=direct.fingerprint(experiment))
            if not args.cached and not dest.exists() and net is None:
                net = line_context(cfg["models"][model], cfg["runtime"], args.device)
                if net.model.training or any(p.requires_grad for p in net.model.parameters()):
                    raise ValueError("Expected a frozen model in evaluation mode")
            if net is not None and not dest.exists() and plan(net.tok, sample, frame) != experiment:
                raise ValueError("Different encoded prefixes")

            def generate():
                with Image.open(crop) as source:
                    return trace.evaluate(net, source.convert("RGB"), experiment)

            readings[case] = memo(dest, ident, generate, args, files)
        if j % 5 == 0:
            print(model, j+1, "of", len(frames), flush=True)
    print(model, summary, flush=True)
    return records


def run(args):
    cfg = load_config(args.config)
    files = {str(p): digest(p) for p in (args.config, __file__, spelling_history.__file__)}
    torch.manual_seed(cfg["seed"])
    samples = repeated.roster(Path(cfg["bench_root"]), args.repeated, True, files)
    src = args.repeated / "design.json"
    files[str(src)] = digest(src)
    frames = list(carriers(args.repeated, samples, files))
    scores, counters, audit = [], [], []
    for model in MODELS:
        records = run_model(args, cfg, model, frames, files)
        if not args.plan:
            terms, freq, quality = spelling_history.summarize(model, samples, records, cfg["seed"])
            audit.append(quality)
            scores.extend(terms)
            counters.extend(freq)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not args.plan:
        out = {}
        for label, rows in (("effects", spelling_history.adjust(scores, MODELS)),
                            ("words", counters), ("audit", audit)):
            path = args.output / f"{label}.csv"
            print(write_table(rows, path), path)
            out[label] = digest(path)
        save(args.output / "inputs.json", dict(inputs=files, outputs=out))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--repeated", type=Path, default=Path("runs/evidence/repeated-spelling"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/spelling-history"))
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--cached", action="store_true")
    run(cli.parse_args())
