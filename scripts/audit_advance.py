#!/usr/bin/env python3
"""Compare fixed, wider and narrower word renderings on the same frozen transcriptions."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

from PIL import Image

import audit_glyph_neighbors as peers
import audit_letter_templates as previous
import audit_matched_letters as matched
from audit_checked_mini import adjusted, batches
import compare_printed_fonts as trial
from probe_printed_pairs import Characters
import read_advance as app
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


MAIN = app.rules.MAIN
TESTS = app.rules.METHODS


class Check:
    """Verify one previous endpoint and use exactly the same font and tokenizer."""

    def __init__(self, font, tok, limit):
        self.templates = app.rules.letter_templates.Templates(font)
        self.engine = app.rules.word_fit.WordFit(font)
        self.tok, self.limit = tok, limit

    def read(self, image, source, before):
        return app.review(image, source, before, self.templates, self.engine, self.tok,
                          self.limit, controls=True)


def evaluate(args, cfg, inputs, part, model, paths, checked):
    prior = read(checked(args.root/"word-fit"/part/(model+".json")))
    if prior.keys() != paths.keys():
        raise ValueError("Unexpected source images")
    engine = Check(args.font, *peers.tokenizers(cfg, model))
    records = {}
    for key, path in paths.items():
        checked(path)
        readings = {}
        with Image.open(path) as image:
            for base in matched.BASES:
                original = prior[key][base]
                pair = original["source"], original["results"]["word_fit"]["pred"]
                if pair not in readings:
                    readings[pair] = engine.read(image, *pair)
                records.setdefault(key, {})[base] = readings[pair]
    dst = args.output/part/(model+".json")
    save(dst, records)
    inputs[str(dst)] = digest(dst)
    print(part, model, len(paths), flush=True)
    return records


def printed(args, cfg, inputs):
    root = args.root/"printed-pairs"
    fixed = args.stage == "fixed"
    receipt = read(root/("fixed.inputs.json" if fixed else "inputs.json"))
    if receipt["inputs"].get(str(args.font)) != inputs[str(args.font)]:
        raise ValueError("Mismatched reference font")
    design = trial.load_observations(Namespace(root=root, fixed=fixed), inputs)
    tables, tests = [], []
    for name in trial.scoring.FORMS if fixed else MODELS:
        prior = root/"fixed"/name/trial.scoring.REFERENCE if fixed else root/name
        tok, limit = (Characters(), 512) if fixed else peers.tokenizers(cfg, name)
        engine = Check(args.font, tok, limit)
        observations, panels = {}, {}
        for s in design:
            key = s["id"]
            data = {}
            for form, file in s["paths"].items():
                src = prior/(Path(file).stem+".json")
                if digest(src) != inputs[str(src)] or digest(file) != inputs[file]:
                    raise ValueError("Changed image or source")
                row = read(src)["result"]
                with Image.open(file) as image:
                    data[form] = engine.read(image, row["raw"], row["word_fit"])
            observations[key] = data
            panels[key] = {}
            for method in ("before", *TESTS):
                texts = {k: q["before"] if method == "before" else q["results"][method]["pred"]
                         for k, q in data.items()}
                panels[key][method] = trial.scoring.indicators(s["record"], texts)
        dest = args.output/args.stage/(name+".json")
        save(dest, observations)
        inputs[str(dest)] = digest(dest)
        faces = sorted({s["face"] for s in design})
        for font in ["all", "other", *faces]:
            rows = [(s["page"], panels[s["id"]]) for s in design
                    if font in ("all", s["face"]) or (font == "other" and s["face"] != trial.scoring.REFERENCE)]
            meta = dict(model=name, font=font)
            for method in ("before", *TESTS):
                counts = Counter()
                for _, p in rows:
                    counts.update(p[method])
                tables.append(dict(**meta, method=method, **counts, cer=counts["edits"]/counts["chars"]))
            if font in ("all", "other") and not fixed:
                effects = [(i, dict(raw=p["before"], word_fit=p[MAIN])) for i, p in rows]
                for metric in ("track", "normal"):
                    tests.append(dict(**meta, **trial.scoring.group_effect(effects, metric)))
        print(name, len(observations), flush=True)
    result = {args.stage: tables}
    if not fixed:
        result["printed-tests"] = list(adjusted(tests, 12))
    return result


def history(args, cfg, inputs, check):
    folder = args.root/"checked"
    guide = read(check(folder/"plan.json"))
    groups = guide["panels"]
    root = Path(cfg["bench_root"])
    rows, paths = {}, {}
    for part, ids in groups.items():
        for row in manifests(args.root, root, part, check):
            key = ids[row["sample_id"]]
            path = check(root/row["image"])
            if digest(path) != key:
                raise ValueError("Mismatched source image")
            record = rows.setdefault(key, dict(row, sample_id=key))
            if any(record.get(k) != row.get(k) for k in ("gt", "spans", "source")):
                raise ValueError("Mismatched label")
            paths[key] = path
    pilot = set(groups["sibling_blocks"].values())
    if (len(paths), len(pilot)) != (876, 103):
        raise ValueError("Missing history")
    summary = []
    for model in MODELS:
        records = evaluate(args, cfg, inputs, "history", model, paths, check)
        for name, keys in [("development", pilot), ("other", rows.keys()-pilot), ("all", rows.keys())]:
            for base in matched.BASES:
                for method in TESTS:
                    stats = previous.archive(rows, records, keys, base, method)
                    summary.append(dict(model=model, subset=name, reference=base, method=method, **stats))
    return dict(history=summary)


def mini(args, cfg, inputs, check):
    upstream = upstream_pairs(args.upstream_root)
    scores, targets = [], []
    for split in ("lock", "dev"):
        files = {}
        rows, cases = peers.bench.roster(Path(cfg["bench_root"]), files, split)
        for f in files:
            check(Path(f))
        paths = {c.key: c.path for c in cases if c.kind == "paragraph"}
        groups = batches(rows, cases, set(), paragraphs=True)
        comparisons = []
        for model in MODELS:
            records = evaluate(args, cfg, inputs, split, model, paths, check)
            for base in matched.BASES:
                items = {k: u[base] for k, u in records.items()}
                for method in TESTS:
                    keys = dict(split=split, reference=base, method=method, model=model)
                    totals = peers.word_totals(groups["chaos_bench_block", "paragraph"], items, method)
                    targets.append(dict(**keys, **totals))
                    estimates = {k: dict(original=q["before"], spaced=q["source"],
                                         pred=q["results"][method]["pred"], pp6=0)
                                 for k, q in items.items()}
                    for r in peers.bench.summarize(groups, estimates, model, upstream):
                        r.update(keys)
                        r.pop("pp6_forwards")
                        comparisons.append({k.replace("spaced", "source"): v for k, v in r.items()})
        scores.extend(adjusted(comparisons, 24*len(TESTS)))
    return dict(scores=scores, targets=targets)


def crossed(args, cfg, inputs, check):
    files = {}
    samples = peers.swap.roster(Path(cfg["bench_root"]), args.root/"repeated-spelling", True, files)
    for f in files:
        check(Path(f))
    paths = {p.stem: p for s in samples for p in s["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Missing or duplicate word layout")
    counts, tests = [], []
    for model in MODELS:
        records = evaluate(args, cfg, inputs, "crossed", model, paths, check)
        for start in matched.BASES:
            values = {}
            for method in ("source", "before", *TESTS):
                results, totals = [], Counter()
                for s in samples:
                    trial = {k: records[p.stem][start] for k, p in s["paths"].items()}
                    texts = {k: q[method] if method in ("source", "before") else q["results"][method]["pred"]
                             for k, q in trial.items()}
                    results.append(peers.swap.scoring.indicators(s, texts))
                    totals.update(results[-1])
                values[method] = results
                counts.append(dict(model=model, base=start, method=method, **totals))
            for ref in ("source", "before"):
                for metric in peers.swap.scoring.ENDPOINTS:
                    d = [a[metric]-b[metric] for a, b in zip(values[MAIN], values[ref], strict=True)]
                    tests.append(dict(model=model, base=start, reference=ref, metric=metric,
                                      n=len(d), wins=d.count(1), losses=d.count(-1), net=sum(d),
                                      exact=exchange(d)))
    return dict(crossed=counts, tests=list(adjusted(tests, 24)))


def run(args):
    modules = (app, app.rules, app.previous, app.previous.match.prior, app.rules.glyphs,
               app.rules.letter_templates, app.rules.letter_geometry, app.rules.word_fit,
               previous, peers, matched, peers.swap.scoring, trial, trial.scoring)
    paths = (args.config, args.font, __file__, *(m.__file__ for m in modules))
    inputs = {str(p): digest(p) for p in paths}
    cfg = load_config(args.config)
    if args.stage in ("fixed", "live"):
        if args.font.name != trial.scoring.REFERENCE:
            raise ValueError("Use the original reference face for the controlled pairs")
        tables = printed(args, cfg, inputs)
    else:
        check = matched.checked_input(args.root/"word-fit"/(args.stage+".inputs.json"), inputs)
        check(args.font)
        check(args.config)
        for module in (app.previous, app.rules.letter_templates, app.rules.glyphs, app.rules.word_fit):
            check(Path(module.__file__))
        fn = dict(history=history, mini=mini, crossed=crossed)[args.stage]
        tables = fn(args, cfg, inputs, check)
    outputs = {}
    for name, table in tables.items():
        file = args.output/(name+".csv")
        print(write_table(table, file), file)
        outputs[name] = digest(file)
    save(args.output/(args.stage+".inputs.json"),
         dict(inputs=inputs, outputs=outputs, revisions=REVISIONS, reference="word_fit"))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/advance-check"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=("history", "crossed", "mini", "fixed", "live"), required=True)
    run(cli.parse_args())
