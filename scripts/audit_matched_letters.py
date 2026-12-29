#!/usr/bin/env python3
"""Test the proposed letter checks on historical paragraphs, both mini splits and word swaps."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

import audit_glyph_neighbors as previous
from audit_checked_mini import adjusted, batches
import read_matched_letters as app
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange
from ocr_mech.report.evidence_tables import MODELS, write_table


BASES = app.prior.BASES


def checked_input(receipt, inputs):
    inputs[str(receipt)] = digest(receipt)
    pinned = read(receipt)["inputs"]

    def validate(path):
        stamp = inputs[str(path)] = digest(path)
        if pinned[str(path)] != stamp:
            raise ValueError(f"Changed observation at {path}")
        return path

    return validate


def run_pair(path, source, tok, em, *, rescore):
    with Image.open(path) as f:
        image = f.convert("RGB")
    out = {}
    for k in BASES:
        raw = source[k]["before"] if rescore else source[k]
        if k == "checked" and raw == out["original"]["before"]:
            record = out["original"]
        else:
            record = app.examine(image, raw, *tok, em, controls=True)
        if rescore:
            prev = app.prior.PRIMARY
            if record["results"][prev]["pred"] != source[k]["results"][prev]["pred"]:
                raise ValueError("First-stage shape check did not replicate")
        out[k] = record
    return out


def archive_stats(rows, results, groups, reference, method):
    totals = Counter()
    flags = Counter()
    fields = []
    for row in rows:
        key = row["sample_id"]
        if key not in groups:
            continue
        record = results[key][reference]
        item = record["results"][method]
        old, new = record["before"], item["pred"]
        totals.update(n=1, changed=old != new, accepted=len(item["edits"]), refused=item["refused"])
        for e in record["offers"]:
            flags.update(offers=1, majority=app.keep(e, "majority"), margin=app.keep(e, "margin"))
        if row["source"] == "chaos_bench_block":
            fields.append(row)
        elif old != new:
            saved = distance(row["gt"], old)-distance(row["gt"], new)
            totals.update(changed_full=1, better=saved > 0, worse=saved < 0, saved=saved)
    data = {r["sample_id"]: results[r["sample_id"]][reference] for r in fields}
    if totals["n"] != len(groups):
        raise ValueError("Incomplete or duplicate comparison")
    return dict(**{name: totals[name] for name in (
        "n", "changed", "accepted", "refused", "changed_full", "better", "worse", "saved",
    )}, **{name: flags[name] for name in ("offers", "majority", "margin")},
        target_images=len(fields), **previous.word_totals(fields, data, method))


def history(args, cfg, em, inputs):
    source = args.root/"checked"
    check = checked_input(source/"inputs.json", inputs)
    guide = read(check(source/"plan.json"))
    root = Path(cfg["bench_root"])
    chosen, sibling = {}, set()
    for group, ids in guide["panels"].items():
        for row in manifests(args.root, root, group, check):
            key = ids[row["sample_id"]]
            path = check(root/row["image"])
            if key != inputs[str(path)]:
                raise ValueError("Changed paragraph")
            before = chosen.setdefault(key, row)
            if any(row.get(k) != before.get(k) for k in ("gt", "spans", "source")):
                raise ValueError("Conflicting annotation")
            if row["image"].startswith("sibling_blocks/"):
                sibling.add(key)
    if len(chosen) != 876 or len(sibling) != 103 or guide["images"].keys() != chosen.keys():
        raise ValueError("Unexpected set of paragraphs")
    rows = [dict(row, sample_id=key) for key, row in chosen.items()]
    stats = []
    for model in MODELS:
        tok = previous.tokenizers(cfg, model)
        source_data = read(check(source/model/"blocks.json"))
        outcomes = {}
        for key, row in chosen.items():
            texts = source_data[key]["texts"]
            records = dict(original=texts["baseline"], checked=texts["checked"])
            outcomes[key] = run_pair(root/row["image"], records, tok, em, rescore=False)
        target = args.output/"history"/(model+".json")
        save(target, outcomes)
        inputs[str(target)] = digest(target)
        for name, keys in (("development", sibling), ("other", chosen.keys()-sibling), ("all", chosen.keys())):
            for base in BASES:
                for method in app.CHECKS:
                    entry = archive_stats(rows, outcomes, keys, base, method)
                    stats.append(dict(model=model, subset=name, reference=base, method=method, **entry))
        print(model, len(outcomes), "paragraphs checked", flush=True)
    return dict(history=stats)


def mini(args, cfg, em, inputs):
    folder = args.root/"glyph-neighbors"
    check = checked_input(folder/"mini.inputs.json", inputs)
    upstream = upstream_pairs(args.upstream_root)
    scores, targets = [], []
    for split in ("lock", "dev"):
        verified = {}
        rows, cases = previous.bench.roster(Path(cfg["bench_root"]), verified, split)
        if any(digest(check(Path(p))) != sha for p, sha in verified.items()):
            raise ValueError("Changed mini manifest")
        groups = batches(rows, cases, set(), paragraphs=True)
        paired = []
        for model in MODELS:
            old = read(check(folder/split/(model+".json")))
            tok = previous.tokenizers(cfg, model)
            observations = {c.key: run_pair(check(c.path), old[c.key], tok, em, rescore=True)
                            for c in cases if c.kind == "paragraph"}
            if observations.keys() != old.keys():
                raise ValueError("Unexpected selection")
            path = args.output/split/(model+".json")
            save(path, observations)
            inputs[str(path)] = digest(path)
            for base in BASES:
                data = {k: r[base] for k, r in observations.items()}
                for method in app.CHECKS:
                    info = dict(split=split, reference=base, method=method, model=model)
                    totals = previous.word_totals(groups["chaos_bench_block", "paragraph"], data, method)
                    targets.append(dict(**info, **totals))
                    estimates = {k: dict(original=row["before"], spaced=row["results"][app.prior.PRIMARY]["pred"],
                                         pred=row["results"][method]["pred"], pp6=0)
                                 for k, row in data.items()}
                    for r in previous.bench.summarize(groups, estimates, model, upstream):
                        r.update(info)
                        r.pop("pp6_forwards")
                        paired.append({k.replace("spaced", "peers"): v for k, v in r.items()})
        scores.extend(adjusted(paired, 24*len(app.CHECKS)))
    return dict(scores=scores, targets=targets)


def crossed(args, cfg, em, inputs):
    folder = args.root/"glyph-neighbors"
    check = checked_input(folder/"crossed.inputs.json", inputs)
    verified = {}
    samples = previous.swap.roster(Path(cfg["bench_root"]), args.root/"repeated-spelling", True, verified)
    for path in verified:
        check(Path(path))
    scores, comparisons = [], []
    scoring = previous.swap.scoring
    for model in MODELS:
        tok = previous.tokenizers(cfg, model)
        stored = read(check(folder/"crossed"/(model+".json")))
        data = {p.stem: run_pair(p, stored[p.stem], tok, em, rescore=True)
                for s in samples for p in s["paths"].values()}
        if len(data) != 120 or data.keys() != stored.keys():
            raise ValueError("Unexpected assignment")
        path = args.output/"crossed"/(model+".json")
        save(path, data)
        inputs[str(path)] = digest(path)
        for base in BASES:
            rows = {}
            for method in ("before", *app.CHECKS):
                values, total = [], Counter()
                for s in samples:
                    pair = {k: data[p.stem][base] for k, p in s["paths"].items()}
                    texts = {k: q["before"] if method == "before" else q["results"][method]["pred"]
                             for k, q in pair.items()}
                    values.append(scoring.indicators(s, texts))
                    total.update(values[-1])
                rows[method] = values
                scores.append(dict(model=model, base=base, method=method, **total))
            for reference in ("before", app.prior.PRIMARY):
                for key in scoring.ENDPOINTS:
                    delta = [x[key]-y[key] for x, y in zip(rows[app.PRIMARY], rows[reference], strict=True)]
                    comparisons.append(dict(model=model, base=base, reference=reference, metric=key,
                                            n=len(delta), wins=delta.count(1), losses=delta.count(-1),
                                            net=sum(delta), exact=exchange(delta)))
    return dict(crossed=scores, tests=list(adjusted(comparisons, 24)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/matched-letters"))
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    stages = dict(history=history, mini=mini, crossed=crossed)
    parser.add_argument("--stage", choices=stages, required=True)
    args = parser.parse_args()
    files = {str(p): digest(p) for p in (args.config, args.font, __file__, previous.__file__,
                                        app.__file__, app.prior.__file__, app.glyphs.__file__)}
    results = stages[args.stage](args, load_config(args.config), app.glyphs.Advances(args.font), files)
    outputs = {}
    for name, stats in results.items():
        path = args.output/(name+".csv")
        print(write_table(stats, path), path)
        outputs[name] = digest(path)
    save(args.output/(args.stage+".inputs.json"), dict(inputs=files, outputs=outputs, revisions=REVISIONS))
