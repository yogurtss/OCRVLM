#!/usr/bin/env python3
"""Trace both OCR budgets back to each crop and score all ten tasks of each historical mini."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path

import audit_print_support as support
import benchmark_registered_mini as registered
import read_text_retention as retained
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import marked_letter, omni_upstream
from ocr_mech.report.evidence_tables import MODELS


repair = registered.repair
bench = repair.bench
rules = retained.rules
SINGLE, JOINT, GUARD = "support_single", "support_checked", rules.MAIN
OUTPUTS = (SINGLE, JOINT, GUARD)
HISTORY = ("baseline", "checked", "word_fit_single", "word_fit_checked", "registered_single",
           "registered_checked", "residual_single", "residual_checked", *OUTPUTS)
TESTS = (("baseline", SINGLE), ("baseline", JOINT), ("checked", JOINT),
         ("word_fit_single", SINGLE), ("word_fit_checked", JOINT),
         ("residual_single", SINGLE), ("residual_checked", JOINT), (JOINT, GUARD))


def share(files, metadata):
    for name, value in metadata.items():
        if files.setdefault(name, value) != value:
            raise ValueError(f"Conflicting files at {name}")


def reference(run, split):
    args = run.args
    folder = args.root/("registered-"+split)
    support.pinned(folder, "inputs.json", run.inputs)
    receipt = read(folder/"inputs.json")
    if receipt["split"] != split or receipt["revisions"] != omni_upstream.REVISIONS:
        raise ValueError("Unexpected prior comparison")
    files = {}
    rows, cases, shared = repair.mini(Namespace(split=split), run.cfg, files)
    for path in files:
        run.verified(Path(path))
    share(run.inputs, files)
    return folder, rows, cases, shared


def strips(run, split, cases):
    """Use the line-only text before any word-crop proposals."""
    folder = run.args.root/"text-readers"
    path = folder/"scores.inputs.json"
    pinned = read(path)
    run.inputs[str(path)] = digest(path)
    values = {}
    for c in cases:
        if c.kind != "paragraph":
            continue
        record = folder/split/f"{c.index:03d}.json"
        info, v = registered.notes.extract(record, pinned["inputs"], run.inputs)
        if (info["kind"] != c.kind or info["identity"] != c.key or
                info["print"]["image"] != run.inputs[str(c.path)] or info["seed"] != run.cfg["seed"]):
            raise ValueError("Wrong strip observations")
        values[c.key] = [t["text"] for t in v]
    return values


def check_inputs(case, native, direct, previous):
    for arm, start in repair.BASES.items():
        item = direct[arm]
        if item["source"] != native[start]:
            raise ValueError("Different starting transcript")
        if case.kind != "paragraph":
            if previous is not None or any(item[k] != native[start] for k in registered.STAGES):
                raise ValueError("Spelling check on non-paragraph")
            continue
        if previous is None:
            raise ValueError("Missing residual review")
        base = "original" if arm == "single" else "checked"
        obs = previous[base]
        received = {k: item[k] for k in ("pred", "edits", "refused")}
        if (obs["source"] != item["source"] or obs["before"] != item["advance"]
                or obs["results"]["registered"] != received):
            raise ValueError("Changed parent of residual check")


def decide(run, c, native, direct, previous, lines, tokenizer):
    check_inputs(c, native, direct, previous)
    texts = dict(baseline=native["original"], checked=native["pred"])
    review, decisions = {}, {}
    for arm, base, suffix in [("single", "original", "single"), ("combined", "checked", "checked")]:
        record = direct[arm]
        source = record["source"]
        residual, final = source, source
        if previous is not None:
            residual = previous[base]["results"]["residual"]["pred"]
            review[base] = run.assess(c.path, source, residual, *tokenizer)
            final = review[base]["results"]["support"]
        texts.update({"word_fit_"+suffix: record["word_fit"], "registered_"+suffix: record["pred"],
                      "residual_"+suffix: residual, "support_"+suffix: final})
    texts[GUARD] = texts[JOINT]
    if c.kind == "paragraph":
        for rule in rules.RULES:
            answer = rules.choose(texts["baseline"], texts[JOINT], lines, rule)
            decisions[rule] = answer
            texts[rule] = answer["pred"]
    return dict(texts=texts, review=review, decisions=decisions, pp6=native["pp6"])


def collect(run, split, cases, folder, model, lines):
    parent = run.args.root/("checked-direct" if split == "lock" else "checked-dev")
    opts = Namespace(output=parent, split=split, cached=True, device=run.args.device)
    observed = {}
    native = bench.inference(opts, run.cfg, model, cases, observed)
    source = read(folder/"inputs.json")["inputs"]
    if any(source[p] != h for p, h in observed.items()):
        raise ValueError("Inconsistent original VLM output")
    share(run.inputs, observed)
    direct = read(run.verified(folder/(model+".json")))
    previous = read(run.verified(run.old/split/(model+".json")))
    if direct.keys() != native.keys() or previous.keys() != lines.keys():
        raise ValueError("Incomplete observation set")
    tok = support.tokenizers(run.cfg, model)
    values = {}
    for c in cases:
        k = c.key
        values[k] = decide(run, c, native[k], direct[k], previous.get(k), lines.get(k), tok)
    path = run.args.output/split/(model+".json")
    save(path, values)
    run.inputs[str(path)] = digest(path)
    return values


def readings(data, method, start="baseline"):
    values = {}
    for k, item in data.items():
        texts = item["texts"]
        if method not in texts:
            continue
        extra = item["decisions"].get(method, {}).get("extra", 0)
        calls = 0 if method.endswith("_single") else item["pp6"]+extra
        values[k] = dict(original=texts[start], spaced=texts["checked"], pred=texts[method], pp6=calls)
    return values


def panels(groups, split, model, data, upstream):
    scoring = bench.scoring
    fields = ("dataset", "task", "groups", "n", "method", "reference", "metric", "delta",
              "ci_low", "ci_high", "base_perfect", "perfect", "rescued", "harmed", "wins", "losses")
    for (source, kind), rows in groups.items():
        dataset = (scoring.DATASETS | scoring.LOCAL)[source]
        pair = upstream if dataset in (scoring.OMNI, scoring.REAL) else scoring.matrix_pair
        names = ("baseline", "checked", *OUTPUTS) if kind == "paragraph" else ("baseline", JOINT)
        keys = [r["sample_id"] for r in rows]
        lookup = {m: {k: dict(pred=data[k]["texts"][m]) for k in keys} for m in names}
        requests = [("baseline", m, m != "baseline") for m in names]
        for v in scoring.measure(rows, lookup, pair, requests):
            if v["method"] == "baseline":
                v.update(ci_low=0., ci_high=0.)
            yield dict(cohort="final_"+split, model=model, protocol="direct", score=v[v["metric"]],
                       **{k: v[k] for k in fields})


def supplementary(groups, model, data, pairs):
    """Within-block changes only. Alternative retention rules share the original pixel checks."""
    for before, method in (*TESTS, *((JOINT, m) for m in rules.RULES[1:])):
        values = readings(data, method, before)
        for key, rows in groups.items():
            counts = Counter(extra=0, reverted=0, edge=0, overhang=0, collapse=0, empty=0)
            if method in rules.RULES:
                for r in rows:
                    decision = data[r["sample_id"]]["decisions"][method]
                    counts.update(extra=decision["extra"], reverted=decision["reverted"])
                    if decision["risk"]:
                        counts[decision["risk"]] += 1
            score, = bench.summarize({key: rows}, values, model, pairs)
            score = {k: v for k, v in score.items() if k not in ("spaced", "method")
                     and not k.startswith("vs_spaced_")}
            yield dict(reference=before, method=method, **score, **counts)


def evaluate(run, split, tables, pairs):
    folder, rows, cases, shared = reference(run, split)
    lines = strips(run, split, cases)
    all_rows = repair.audit.batches(rows, cases, set())
    sections = {k: v for k, v in all_rows.items() if k[1] == "paragraph"}
    old = repair.audit.batches(rows, cases, shared)
    effects, increments, output = defaultdict(list), [], {}
    for model in MODELS:
        data = output[model] = collect(run, split, cases, folder, model, lines)
        for method in OUTPUTS:
            batch = readings(data, method)
            for name, groups in (("scores", all_rows), ("distinct", old)):
                mode = "single" if method == SINGLE else "combined"
                for r in repair.score(groups, batch, model, pairs, mode):
                    r["variant"] = method
                    if r["scope"] == "paragraph":
                        r["method"] = method
                    effects[name, method].append(dict(split=split, **r))
        tables["panels"].extend(panels(all_rows, split, model, data, pairs))
        increments.extend(dict(split=split, **row) for row in supplementary(sections, model, data, pairs))
        print(split, model, len(data), "requests", flush=True)
    for (name, _), items in effects.items():
        tables[name].extend(support.adjusted(items, 30))
    tables["increment"].extend(support.adjusted(increments, 12*(len(TESTS)+len(rules.RULES)-1)))

    # Spelling anchors are used only after all readings and choices are frozen.
    roster, notes = registered.notes.roster(Path(run.cfg["bench_root"]), split, run.inputs)
    words = []
    targets = [r for r, c in roster]
    contrasts = [(k, k) for k in HISTORY]+list(TESTS)
    for model, data in output.items():
        subset = {k: {m: data[k]["texts"][m] for m in HISTORY} for k in notes}
        for row in marked_letter.nearby.evaluate(targets, notes, subset, contrasts):
            words.append(dict(split=split, model=model, **row))
        for row in marked_letter.summarize(targets, notes, subset, HISTORY):
            tables["letters"].append(dict(split=split, model=model, **row))
    tables["words"].extend(marked_letter.nearby.adjusted(words, len(TESTS)*len(MODELS)))


def main(args):
    run = support.Study(args)
    for p in (__file__, support.__file__, retained.__file__, rules.__file__, retained.printed_words.__file__,
              registered.__file__, registered.notes.__file__, repair.__file__, bench.__file__,
              repair.audit.__file__, marked_letter.__file__, marked_letter.nearby.__file__,
              omni_upstream.__file__):
        share(run.inputs, {str(p): digest(p)})
    pairs = omni_upstream.upstream_pairs(args.upstream_root)
    tables = defaultdict(list)
    for split in bench.SPLITS:
        evaluate(run, split, tables, pairs)
    run.publish(tables)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/final-audit"))
    cli.add_argument("--device", default="cuda:0", help="Match the original runtime. Scoring runs on CPU.")
    cli.add_argument("--cached", action="store_true")
    cli.set_defaults(stage="mini")
    main(cli.parse_args())
