#!/usr/bin/env python3
"""Re-evaluate word shape vetoes with the previous reader's transcripts held fixed."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

import audit_print_support as prior
from audit_checked_mini import adjusted
from audit_glyph_neighbors import tokenizers
from benchmark_frozen_mini import fingerprint
from probe_spaced_blocks import memo
import read_font_check as app
from run_hncd_config import load_config
from ocr_mech.config import digest, read
from ocr_mech.metrics import print_context, print_transfer, target_spelling
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS


RAW, REF, MAIN = "source", "support", app.rules.MAIN
METHODS = (RAW, REF, *app.rules.METHODS)
TRANSFER = {"transfer": "print-transfer", "extra": "print-extra"}


class Study(prior.Study):
    """Immutable inputs for published controls and for the proposed word check."""

    def __init__(self, args):
        self.args = args
        self.cfg = load_config(args.config)
        self.old = args.root/TRANSFER.get(args.stage, "print-support")
        self.inputs = {}
        receipt = "inputs.json" if args.stage in TRANSFER else args.stage+".inputs.json"
        prior.pinned(self.old, receipt, self.inputs)
        self.previous = read(self.old/receipt).get("stamp")
        if args.stage not in TRANSFER and not self.previous:
            raise ValueError("Missing page evidence stamp")
        for path in args.references[:2]+[args.config]:
            self.verified(path)
        for path in args.references[2:]:
            if self.inputs.setdefault(str(path), digest(path)) != digest(path):
                raise ValueError("Inconsistent font file")
        deps = (prior, app, app.rules, app.rules.word_fit, app.support, prior.rules,
                prior.earlier, print_context, print_transfer, target_spelling,
                prior.earlier.trial.scoring, prior.earlier.peers.swap.scoring)
        files = [args.config, *args.references, __file__, *(m.__file__ for m in deps)]
        code = {str(f): digest(f) for f in files}
        self.inputs.update(code)
        self.stamp = fingerprint(dict(code=code, references=[str(p) for p in args.references]))
        self.library = app.rules.Library(args.references)
        self.engine = prior.rules.registered_edit.Registered(args.references[:2]) if args.stage in TRANSFER else None

    def previous_edits(self, p, record, tokenizer, limit):
        texts = record["results"]
        source, previous = texts[RAW], texts["residual"]
        notes = []
        if source != previous:
            if self.engine is not None:
                with Image.open(p) as image:
                    notes = prior.rules.evidence(image, source, previous, self.engine)
            else:
                identity = dict(stamp=self.previous, image=self.inputs[str(p)], source=source, previous=previous)
                key = fingerprint(identity)
                if key != record["observation"]:
                    raise ValueError("Stale support record")
                path = self.old/"observations"/key[:2]/(key+".json")
                notes = memo(self.verified(path), identity, None, Namespace(cached=True), self.inputs)
        approved = prior.rules.select(source, previous, notes)
        result = app.support.apply(source, approved, tokenizer, limit)
        if result["pred"] != texts[REF]:
            raise ValueError("Previous transcript failed independent replay")
        return result["edits"]

    def assess(self, path, record, tokenizer, limit):
        texts = record["results"]
        source, previous = texts[RAW], texts[REF]
        approved = self.previous_edits(path, record, tokenizer, limit)
        identity = dict(stamp=self.stamp, image=self.inputs[str(path)], source=source, previous=previous,
                        sites=fingerprint(approved))
        key = fingerprint(identity)
        log = self.args.output/"observations"/key[:2]/(key+".json")

        def inspect():
            with Image.open(path) as im:
                return self.library.measure(im, source, previous, approved)

        notes = memo(log, identity, inspect, self.args, self.inputs) if approved else []
        outputs = {RAW: source, REF: previous}
        refused = []
        for mode in app.rules.METHODS:
            selected = app.rules.select(source, previous, notes, mode)
            outcome = app.support.apply(source, selected, tokenizer, limit)
            outputs[mode] = outcome["pred"]
            if outcome["refused"]:
                refused.append(mode)
        return dict(results=outputs, observation=key if notes else None, refused=refused)

    def batch(self, model, paths, paired=False):
        stage = self.args.stage
        old = read(self.verified(self.old/stage/(model+".json")))
        if old.keys() != paths.keys():
            raise ValueError("Unexpected observations")
        engine = (prior.earlier.Characters(), 512) if stage == "fixed" else tokenizers(self.cfg, model)
        records = {}
        for i, (k, item) in enumerate(old.items(), 1):
            sites = paths[k] if paired else dict.fromkeys(prior.BASES, paths[k])
            if item.keys() != sites.keys():
                raise ValueError("Missing print source")
            records[k] = {s: self.assess(self.verified(sites[s]), v, *engine) for s, v in item.items()}
            if i % 100 == 0 or i == len(old):
                print(stage, model, i, "of", len(old), flush=True)
        self.keep(model, records)
        return records


def history(run):
    bench = Path(run.cfg["bench_root"])
    plan = read(run.verified(run.args.root/"checked"/"plan.json"))
    rows, files = {}, {}
    for part, ids in plan["panels"].items():
        for row in prior.earlier.manifests(run.args.root, bench, part, run.verified):
            key = ids[row["sample_id"]]
            files[key] = run.verified(bench/row["image"])
            if digest(files[key]) != key:
                raise ValueError("Wrong image")
            rows[key] = row
    if len(files) != 876:
        raise ValueError("Missing page")
    scores = []
    for model in MODELS:
        readings = run.batch(model, files)
        for base in prior.BASES:
            for method in METHODS:
                z = Counter(n=0, edited=0, refused=0, changed=0, targets=0, whole=0, official=0,
                            labeled=0, full=0, full_changes=0, better=0, worse=0, saved=0)
                for key, row in rows.items():
                    v = readings[key][base]
                    start, before, text = [v["results"][m] for m in (RAW, REF, method)]
                    z.update(n=1, refused=method in v["refused"], edited=len(prior.rules.edits(start, text)),
                             changed=before != text)
                    if row["source"] == "chaos_bench_block":
                        z.update(labeled=1)
                        for span in row["spans"]:
                            t = span["visible"]
                            z.update(official=t in text)
                            if span["prior"] != t:
                                z.update(targets=1, whole=bool(target_spelling.occurrences(text, t)))
                    else:
                        gain = 0 if start == text else distance(start, row["gt"])-distance(text, row["gt"])
                        z.update(full=1, full_changes=start != text, better=gain > 0, worse=gain < 0, saved=gain)
                scores.append(dict(model=model, base=base, method=method, **z))
    return dict(history=scores)


def crossed(run):
    swap = prior.earlier.peers.swap
    files = {}
    samples = swap.roster(Path(run.cfg["bench_root"]), run.args.root/"repeated-spelling", True, files)
    paths = {p.stem: p for s in samples for p in s["paths"].values()}
    if len(paths) != 120:
        raise ValueError("Incomplete spelling swap")
    scores = []
    for model in MODELS:
        data = run.batch(model, paths)
        for base in prior.BASES:
            for method in METHODS:
                z = Counter()
                for s in samples:
                    texts = {k: data[p.stem][base]["results"][method] for k, p in s["paths"].items()}
                    z.update(swap.scoring.indicators(s, texts))
                scores.append(dict(model=model, base=base, method=method, **z))
    return dict(crossed=scores)


def printed(run):
    stage = run.args.stage
    context = stage == "context"
    if context:
        design = read(run.verified(run.args.root/"print-context"/"design.json"))
        files = {str(i): {f: Path(p) for f, p in s["paths"].items()} for i, s in enumerate(design)}
    else:
        opts = Namespace(root=run.args.root/"printed-pairs", fixed=stage == "fixed")
        design = prior.earlier.trial.load_observations(opts, run.inputs)
        files = {s["id"]: {f: Path(p) for f, p in s["paths"].items()} for s in design}
    if len(design) != 240:
        raise ValueError("Missing paired image")
    summary = []
    for model in (prior.earlier.trial.scoring.FORMS if stage == "fixed" else MODELS):
        data = run.batch(model, files, True)
        results = defaultdict(Counter)
        for i, s in enumerate(design):
            pair = data[str(i) if context else s["id"]]
            face = s["record"]["face"] if context else s["face"]
            for method in METHODS:
                texts = {k: r["results"][method] for k, r in pair.items()}
                if context:
                    values = print_context.indicators(s["record"], s["mode"], texts)
                else:
                    values = prior.earlier.trial.scoring.indicators(s["record"], texts)
                for f in ("all", face):
                    results[f, method].update(values)
        for (f, method), z in sorted(results.items()):
            summary.append(dict(model=model, font=f, method=method, **z, cer=z["edits"]/z["chars"]))
    return {stage: summary}


def effects(model, cases):
    for reference in (RAW, REF):
        for metric in ("track", "normal", "edits", "swap"):
            per_group = Counter()
            for group, outcomes in cases:
                def value(method):
                    by_layout, changes = outcomes[method]
                    if metric == "swap":
                        return changes[metric]
                    sign = -1 if metric == "edits" else 1
                    return sign*sum(by_layout[k][metric] for k in print_transfer.VALID)

                per_group[group] += value(MAIN)-value(reference)
            if per_group.keys() != set(range(24)):
                raise ValueError("Missing word group")
            d = list(per_group.values())
            yield dict(model=model, reference=reference, metric=metric, n=len(d), wins=sum(x > 0 for x in d),
                       losses=sum(x < 0 for x in d), net=sum(d), exact=exchange(d))


def outside(run):
    stage = run.args.stage
    design = read(run.verified(run.old/"design.json"))
    paths = {p for s in design for group in s["paths"].values() for p in group.values()}
    if len(design) != 48 or len(paths) != 576:
        raise ValueError("Missing word, font or layout")
    scores, swaps, tests = [], [], []
    for model in MODELS:
        tokenizer, limit = tokenizers(run.cfg, model)
        stamp = digest(run.verified(run.old/model/"settings.json"))
        totals, repeats, data, cases = defaultdict(Counter), defaultdict(Counter), {}, []
        for i, sample in enumerate(design):
            items = {}
            for form, layouts in sample["paths"].items():
                for layout, name in layouts.items():
                    p = run.verified(Path(name))
                    obs = read(run.verified(run.old/model/(p.stem+".json")))
                    if (obs["identity"] != dict(config=stamp, image=digest(p))
                            or obs["digest"] != fingerprint(obs["result"]) or obs["result"]["pp6"]):
                        raise ValueError("Unmatched raw transcript")
                    texts = obs["result"]["texts"]
                    v = dict(results=dict(source=texts["raw"], residual=texts["residual"], support=texts["support"]))
                    record = run.assess(p, v, tokenizer, limit)
                    data[name] = record
                    items[form, layout] = record["results"]
            values = {}
            for method in METHODS:
                texts = {k: item[method] for k, item in items.items()}
                values[method] = print_transfer.outcomes(sample["record"], texts)
                individual, repeated = values[method]
                for f in ("all", sample["face"]):
                    repeats[f, method].update(repeated)
                    for layout, result in individual.items():
                        totals[f, layout, method].update(result)
                        if layout in print_transfer.VALID:
                            totals[f, "readable", method].update(result)
            cases.append((sample["page"], values))
            if (i+1) % 8 == 0:
                print(stage, model, i+1, "of", len(design), flush=True)
        run.keep(model, data)
        for (f, layout, method), z in sorted(totals.items()):
            scores.append(dict(model=model, font=f, layout=layout, method=method, **z,
                               cer=z["edits"]/z["chars"] if z["chars"] else None))
        for (f, method), z in sorted(repeats.items()):
            swaps.append(dict(model=model, font=f, method=method, **z))
        tests.extend(effects(model, cases))
    return {stage: scores, stage+"-swaps": swaps, stage+"-tests": adjusted(tests, 24)}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/font-check"))
    cli.add_argument("--references", type=Path, nargs=4, required=True)
    cli.add_argument("--cached", action="store_true")
    stages = dict(history=history, crossed=crossed, fixed=printed, live=printed, context=printed,
                  transfer=outside, extra=outside)
    cli.add_argument("--stage", choices=stages, required=True)
    opts = cli.parse_args()
    study = Study(opts)
    study.publish(stages[opts.stage](study))
