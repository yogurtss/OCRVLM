#!/usr/bin/env python3
"""Measure RGB registration and projected edit evidence on four frozen transcript collections."""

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
import read_registered as app
from benchmark_frozen_mini import fingerprint
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


MAIN = app.rules.MAIN
TESTS = app.rules.METHODS


class Check:
    """Cache pixel measurements by the actual image, unedited transcription and protocol."""

    def __init__(self, args, inputs, tokenizer, limit):
        self.engine = app.rules.Registered([args.font, args.alternative])
        self.tok, self.limit = tokenizer, limit
        self.args, self.inputs = args, inputs

    def read(self, path, prior):
        source = prior["source"]
        before = prior["results"][app.prior.rules.MAIN]["pred"]
        identity = dict(protocol=self.args.stamp, image=digest(path), text=source)
        key = fingerprint(identity)
        file = self.args.output/"measurements"/key[:2]/(key+".json")
        if identity["image"] != self.inputs[str(path)]:
            raise ValueError("Different paragraph pixels")

        def compute():
            with Image.open(path) as image:
                return self.engine.observe(image, source, controls=True)

        observations = memo(file, identity, compute, self.args, self.inputs)
        score = app.review(source, before, observations, self.tok, self.limit, TESTS)
        return dict(score, evidence=key)


def evaluate(args, cfg, inputs, part, model, paths, checked):
    prior = read(checked(args.root/"advance-check"/part/(model+".json")))
    if prior.keys() != paths.keys():
        raise ValueError("Unexpected source images")
    engine = Check(args, inputs, *peers.tokenizers(cfg, model))
    records = {}
    for i, (key, path) in enumerate(paths.items(), 1):
        checked(path)
        records[key] = {arm: engine.read(path, prior[key][arm]) for arm in matched.BASES}
        if i % 50 == 0:
            print(part, model, i, "of", len(paths), flush=True)
    dst = args.output/part/(model+".json")
    save(dst, records)
    inputs[str(dst)] = digest(dst)
    print(part, model, len(paths), flush=True)
    return records


def comparison(data, method):
    if method != app.rules.ALONE:
        return data
    # The independent registration pass starts from the exact source string.
    return {k: {arm: dict(item, before=item["source"]) for arm, item in record.items()}
            for k, record in data.items()}


def printed(args, cfg, inputs, check):
    root = args.root/"printed-pairs"
    fixed = args.stage == "fixed"
    receipt = read(root/("fixed.inputs.json" if fixed else "inputs.json"))
    if receipt["inputs"].get(str(args.font)) != inputs[str(args.font)]:
        raise ValueError("Mismatched reference font")
    design = trial.load_observations(Namespace(root=root, fixed=fixed), inputs)
    tables, tests = [], []
    for name in trial.scoring.FORMS if fixed else MODELS:
        prior = read(check(args.root/"advance-check"/args.stage/(name+".json")))
        tok, limit = (Characters(), 512) if fixed else peers.tokenizers(cfg, name)
        engine = Check(args, inputs, tok, limit)
        observations, panels = {}, {}
        for i, s in enumerate(design, 1):
            key = s["id"]
            data = {k: engine.read(Path(path), prior[key][k]) for k, path in s["paths"].items()}
            if i % 50 == 0:
                print(name, i, "of", len(design), flush=True)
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
                    stats = previous.archive(rows, comparison(records, method), keys, base, method)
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
                for method in TESTS:
                    items = {k: u[base] for k, u in comparison(records, method).items()}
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
    modules = (app, app.prior, app.prior.rules, app.prior.previous.match.prior, app.rules,
               app.rules.print_alignment, app.rules.glyph_neighbors, app.rules.letter_templates,
               app.rules.letter_geometry, app.rules.word_fit, previous, peers, matched,
               peers.swap.scoring, trial, trial.scoring)
    inputs = {str(p): digest(p) for p in (args.config, args.font, args.alternative, __file__,
                                        *(m.__file__ for m in modules))}
    args.stamp = fingerprint(dict(inputs=inputs, faces=[str(args.font), str(args.alternative)]))
    prior = args.root/"advance-check"
    receipt = prior/(args.stage+".inputs.json")
    check = matched.checked_input(receipt, inputs)
    for path in read(receipt)["inputs"]:
        check(Path(path))
    for key, stamp in read(receipt)["outputs"].items():
        path = prior/(key+".csv")
        if digest(path) != stamp:
            raise ValueError("Changed reference score")
        inputs[str(path)] = stamp
    for p in (args.font, args.config, app.prior.__file__, app.prior.rules.__file__):
        check(Path(p))
    cfg = load_config(args.config)
    action = dict(history=history, mini=mini, crossed=crossed, fixed=printed, live=printed)[args.stage]
    tables = action(args, cfg, inputs, check)
    outputs = {}
    for name, table in tables.items():
        file = args.output/(name+".csv")
        print(write_table(table, file), file)
        outputs[name] = digest(file)
    save(args.output/(args.stage+".inputs.json"),
         dict(inputs=inputs, outputs=outputs, revisions=REVISIONS, protocol=args.stamp,
              reference="advance", standalone="source"))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/registered"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--cached", action="store_true")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=("history", "crossed", "mini", "fixed", "live"), required=True)
    run(cli.parse_args())
