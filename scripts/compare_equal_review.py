#!/usr/bin/env python3
"""Apply the same fixed letter check to each of six starting transcripts, including PP6."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import audit_repair_mini as main
import audit_spelling_neighbors as location
import benchmark_ocr_repair as repair
import compare_text_readers as starts
import probe_repeated_spelling as swap
from audit_checked_mini import adjusted, batches
from audit_glyph_neighbors import tokenizers
from audit_matched_letters import checked_input
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import marked_letter as letters
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


PRIMARY = ("original", "checked")
PP6 = ("pp6_lines", "pp6_votes")
READERS = (*PRIMARY, *starts.BLOCKS)
TESTS = [(name, method) for method in PRIMARY for name in starts.BLOCKS]


class Codepoints:
    """A lossless transcription of PP6 characters. Does not call a VLM tokenizer."""

    @staticmethod
    def encode(text, **kwargs):
        return list(map(ord, text))

    @staticmethod
    def decode(ids, **kwargs):
        return "".join(map(chr, ids))


def review(engine, pure, path, initial, previous, shared):
    if not set(READERS) <= initial.keys() or set(previous) != set(PRIMARY):
        raise ValueError("Missing initial or earlier final texts")
    results, seen = {}, {}
    with Image.open(path) as image:
        for k in READERS:
            text = initial[k]
            cache = shared if k in PP6 else seen
            if text not in cache:
                checker = pure if k in PP6 else engine
                result = checker.review(image, text)
                cache[text] = dict(before=text, pred=result["pred"], shape=result["shaped"],
                                   geometry=len(result["geometry_edits"]), extra=len(result["edits"]))
            item = cache[text]
            if k in PRIMARY and item["pred"] != previous[k]:
                raise ValueError("Did not reproduce earlier word check")
            results[k] = item
    return results


def engines(args, cfg, model):
    tok, limit = tokenizers(cfg, model)
    ctx = SimpleNamespace(tok=tok, encode=lambda s: tok.encode(s, add_special_tokens=False))
    return ctx, limit, repair.Paragraph(args.font, tok, limit)


def paired(groups, records, upstream, split, model):
    for ref, name in TESTS:
        data = {k: dict(original=v[ref]["pred"], spaced=v[name]["before"], pred=v[name]["pred"], pp6=0)
                for k, v in records.items()}
        for (_, scope), examples in groups.items():
            keys = [row["sample_id"] for row in examples]
            info = repair.bench.scoring.score(examples, {
                arm: {k: dict(pred=data[k][field]) for k in keys}
                for arm, field in (("baseline", "original"), ("revised", "spaced"), ("evidence", "pred"))
            }, model, scope, upstream)
            info["method"] = name
            info["reference_score"] = info.pop("baseline")
            info["source"] = info.pop("revised")
            info["empty"] = sum(not data[k]["original"] for k in keys)
            info["reference_changes"] = sum(records[k][ref]["before"] != data[k]["original"] for k in keys)
            yield dict(split=split, reference=ref, **{k: v for k, v in info.items()
                                                     if not k.startswith("vs_revised_")})


def check_shared(shared, results):
    current = {k: [v[name] for name in PP6] for k, v in results.items()}
    if shared is not None and current != shared:
        raise ValueError("The standalone control cannot depend on the VLM")
    return current


def mini(args, cfg, inputs, pure):
    split = args.stage
    root = Path(cfg["bench_root"])
    upstream = upstream_pairs(args.upstream_root)
    rows, cases = repair.bench.roster(root, inputs, split)
    groups = batches(rows, cases, set(), paragraphs=True)
    previous = main.load_outputs(args.root, split, cases, MODELS, inputs)
    samples, notes = location.roster(root, split, inputs)
    marked = [r for r, _ in samples]
    reader = args.root/"text-readers"
    log = reader/"inputs.json"
    inputs[str(log)] = digest(log)
    stamps = read(log)
    source = {}
    for c in cases:
        if c.kind == "paragraph":
            meta, data = location.extract(reader/split/f"{c.index:03d}.json", stamps, inputs)
            if (meta["identity"], meta["kind"]) != (c.key, "paragraph") or inputs[str(c.path)] != stamps[str(c.path)]:
                raise ValueError("Mismatched PP6 input")
            source[c.key] = data
    scores, words, chars = [], [], []
    shared, controls = {k: {} for k in source}, None
    for model in MODELS:
        ctx, limit, engine = engines(args, cfg, model)
        records = {}
        for c in cases:
            if c.kind != "paragraph":
                continue
            k = c.key
            old = previous[model][k]
            first = old["single"]["source"]
            initial = dict(original=first, checked=old["combined"]["source"],
                           **starts.controls(ctx, first, source[k], limit))
            final = dict(original=old["single"]["pred"], checked=old["combined"]["pred"])
            records[k] = review(engine, pure, c.path, initial, final, shared[k])
        controls = check_shared(controls, records)
        scores.extend(paired(groups, records, upstream, split, model))
        values = {k: {name: records[k][name]["pred"] for name in READERS} for k in notes}
        pairs = [(m, m) for m in READERS] + TESTS
        for item in letters.nearby.evaluate(marked, notes, values, pairs):
            words.append(dict(model=model, split=split, **item))
        for item in letters.summarize(marked, notes, values, READERS):
            chars.append(dict(model=model, split=split, **item))
        path = args.output/(model+".json")
        save(path, records)
        inputs[str(path)] = digest(path)
        print(model, split, len(records), flush=True)
    return dict(scores=list(adjusted(scores, 96)), words=list(letters.nearby.adjusted(words, 24)), letters=chars)


def crossed(args, cfg, inputs, pure):
    parent = args.root/"word-fit"
    verify = checked_input(parent/"crossed.inputs.json", inputs)
    folder = args.root/"repeated-spelling"
    opts = Namespace(output=folder, cached=True, device=args.device)
    receipt = folder/"inputs.json"
    inputs[str(receipt)] = digest(receipt)
    files = {}
    samples = swap.roster(Path(cfg["bench_root"]), folder, True, files)
    shared = {p.stem: {} for s in samples for p in s["paths"].values()}
    if len(shared) != 120:
        raise ValueError("Incomplete positional contrasts")
    counts, tests, controls = [], [], None
    for model in MODELS:
        previous = read(verify(parent/"crossed"/(model+".json")))
        initial = swap.infer(opts, cfg, model, samples, files)
        _, _, engine = engines(args, cfg, model)
        records = {}
        for s in samples:
            for v, p in s["paths"].items():
                final = {n: previous[p.stem][n]["results"]["word_fit"]["pred"] for n in PRIMARY}
                records[p.stem] = review(engine, pure, p, initial[s["key"]][v], final, shared[p.stem])
        controls = check_shared(controls, records)
        scores = {}
        for name in READERS:
            totals = Counter()
            scores[name] = []
            for s in samples:
                texts = {v: records[p.stem][name]["pred"] for v, p in s["paths"].items()}
                case = swap.scoring.indicators(s, texts)
                scores[name].append(case)
                totals.update(case)
            counts.append(dict(model=model, method=name, **totals))
        for ref, name in TESTS:
            for metric in swap.scoring.ENDPOINTS:
                d = [a[metric]-b[metric] for a, b in zip(scores[name], scores[ref], strict=True)]
                tests.append(dict(model=model, method=name, reference=ref, metric=metric, n=len(d),
                                  wins=d.count(1), losses=d.count(-1), net=sum(d), exact=exchange(d)))
        path = args.output/(model+".json")
        save(path, records)
        inputs[str(path)] = digest(path)
        print(model, "crossed", len(records), flush=True)
    stamps = read(receipt)["inputs"]
    if any(stamps[f] != sha for f, sha in files.items()):
        raise ValueError("Changed spelling experiment")
    inputs.update(files)
    return dict(scores=counts, tests=list(adjusted(tests, 48)))


def run(args):
    args.output = args.output/args.stage
    cfg = load_config(args.config)
    paths = (args.config, __file__, main.__file__, location.__file__, repair.__file__, starts.__file__,
             starts.words.__file__, swap.__file__, swap.scoring.__file__, args.font,
             repair.app.__file__, repair.app.rules.__file__, letters.__file__, letters.nearby.__file__)
    inputs = {str(p): digest(p) for p in paths}
    pure = repair.Paragraph(args.font, Codepoints(), float("inf"))
    tables = (crossed if args.stage == "crossed" else mini)(args, cfg, inputs, pure)
    outputs = {}
    for key, result in tables.items():
        path = args.output/(key+".csv")
        print(write_table(result, path), path)
        outputs[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs, revisions=REVISIONS))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--stage", required=True, choices=("lock", "dev", "crossed"))
    p.add_argument("--device", default="cuda:0", help="Original inference device for cache verification")
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence/equal-review"))
    p.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    run(p.parse_args())
