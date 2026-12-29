#!/usr/bin/env python3
"""Re-score original and replayed table reads, including every refusal to shorten a row."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

from PIL import Image

from audit_checked_mini import batches
import benchmark_checked_mini as bench
import compare_archived_decoders as archive
import read_table_width as single
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.scope_review import preserve_table
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, evaluate
from ocr_mech.metrics.mini_cases import evaluate_cases
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


SOURCES = {
    "lock": ("legacy", ["mini"], 49),
    "other": ("legacy", ["real", "virgin", "virgin_v2"], 161),
    "public": ("docs", ["public_dev", "public_test", "screen_check", "screen_repeat"], 112),
    "natural": ("blocks", ["natural_blocks"], 26),
}


def replay(root, data, model, files):
    for name, (folder, groups, n) in SOURCES.items():
        rows, records = [], defaultdict(dict)
        for cohort in groups:
            part, systems = matrix_data(root / folder, model, [cohort], data, files)
            for r in part:
                if r["task"] != "table":
                    continue
                rows.append(r)
                k = r["sample_id"]
                raw, grid = (systems[key][k] for key in ("baseline", "document_evidence"))
                records["baseline"][k] = raw["pred"]
                records["checked"][k] = preserve_table(raw, grid)[0]
        if len(rows) != n or len(records["checked"]) != n:
            raise ValueError(f"Wrong number of tables in {name}")
        yield name, rows, records


def from_direct(args, data, model, split, files):
    rows, cases = bench.roster(data, files, split)
    root = args.root / ("checked-dev" if split == "dev" else "checked-direct")
    receipt = root / "scores.inputs.json"
    files[str(receipt)] = digest(receipt)
    info = read(receipt)
    if (info["revisions"] != REVISIONS or info["split"] != split
            or info["output"] != digest(root / "scores.csv")):
        raise ValueError("Wrong primary receipt")
    tables = batches(rows, cases, set())
    selected = {r["sample_id"] for (_, kind), group in tables.items() if kind == "table" for r in group}
    panel = [r for r in rows if r["sample_id"] in selected]
    methods = {"baseline": {}, "checked": {}}
    for c in cases:
        if c.key not in selected:
            continue
        path = root / model / "checked" / f"{c.index:03d}.json"
        files[str(path)] = digest(path)
        rec = read(path)
        if (files[str(path)] != info["inputs"][str(path)] or rec["identity"]["key"] != c.key
                or rec["identity"]["image"] != digest(c.path)
                or rec["digest"] != bench.direct.fingerprint(rec["result"])):
            raise ValueError("Changed cache")
        methods["baseline"][c.key] = rec["result"]["original"]
        methods["checked"][c.key] = rec["result"]["pred"]
    if len(panel) != (59 if split == "dev" else 49):
        raise ValueError("Missing direct table")
    return panel, methods


def score(rows, original, result, pairs):
    name = DATASETS.get(rows[0]["source"])
    make = evaluate if name in (OMNI, REAL) else evaluate_cases

    def quality(values):
        chosen = {k: dict(pred=t) for k, t in values.items()}
        return make(rows, chosen, pairs) if make is evaluate else make(rows, chosen)

    a, av, _ = quality(original)
    b, bv, _ = quality(result)
    changes = [y-x for x, y in zip(av, bv, strict=True)]
    signs = [int(x > 1e-12)-int(x < -1e-12) for x in changes]
    return dict(dataset=a["dataset"], n=a["n"], groups=a["groups"], before=a["teds"], score=b["teds"],
                before_structure=a["teds_s"], structure=b["teds_s"], wins=signs.count(1),
                losses=signs.count(-1), changed=sum(original[k] != result[k] for k in result))


def audit(name, model, rows, records, root, files, pairs, seen):
    groups = defaultdict(list)
    flags = {}
    for row in rows:
        key = row["sample_id"]
        groups[row["source"]].append(row)
        path = root / row["image"]
        files[str(path)] = digest(path)
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            stamp = rgb.size, sha256(rgb.tobytes()).hexdigest()
            seen[stamp].add((name, key))
            for method, texts in records.items():
                s = texts[key]
                v = single.check(rgb, s)
                options = dict(syntax=v.get("candidate", s), lines=v["pred"])
                for t in options.values():
                    if (re.sub(r"<[felux]cel>|<nl>", "", t) != re.sub(r"<[felux]cel>|<nl>", "", s)
                            or t.count("<ecel>") != s.count("<ecel>")):
                        raise ValueError("Changed cell contents")
                    if t != s and (not single.well_formed_table(t) or single.well_formed_table(s)):
                        raise ValueError("Unwarranted edit")
                flags[method, key] = dict(**options, adjacent=single.PAIR in s,
                                          invalid=("<nl>" in s and not single.well_formed_table(s)))
    for source, items in groups.items():
        for method, original in records.items():
            values = {r["sample_id"]: flags[method, r["sample_id"]] for r in items}
            for policy in ("syntax", "lines"):
                edited = {k: v[policy] for k, v in values.items()}
                prior = {k: original[k] for k in edited}
                yield dict(cohort=name, model=model, source=source, reader=method, policy=policy,
                           adjacent=sum(v["adjacent"] for v in values.values()),
                           invalid=sum(v["invalid"] for v in values.values()),
                           **score(items, prior, edited, pairs))


def run(args):
    cfg = load_config(args.config)
    data = Path(cfg["bench_root"])
    files = {str(p): digest(p) for p in (args.config, __file__, single.__file__, archive.INDEX)}
    if files[str(archive.INDEX)] != archive.PIN:
        raise ValueError("Changed historical reads")
    pairs = upstream_pairs(args.upstream)
    totals = []
    for model in MODELS:
        seen = defaultdict(set)
        for name, rows, records in replay(args.root, data, model, files):
            if name == "lock":
                if not args.history_only:
                    panel, current = from_direct(args, data, model, name, files)
                    if rows != panel or records != current:
                        raise ValueError("Direct and replayed table outputs differ")
                if model in archive.MODELS:
                    full, _ = bench.roster(data, files, "lock")
                    past = archive.baselines(args, full, model, files, read(archive.INDEX))
                    records.update({m: {k: r["pred"] for k, r in past[m].items()} for m in archive.DECODERS})
            totals.extend(audit(name, model, rows, records, data, files, pairs, seen))
        if not args.history_only:
            rows, records = from_direct(args, data, model, "dev", files)
            totals.extend(audit("dev", model, rows, records, data, files, pairs, seen))
        print(model, "images", sum(map(len, seen.values())), "distinct RGB", len(seen), flush=True)
    print(write_table(totals, args.output), args.output)
    save(args.output.with_suffix(".inputs.json"), dict(inputs=files, revisions=REVISIONS,
                                                       output=digest(args.output)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--archive", type=Path, default=Path("runs/ds_dcd_lockbox/mini_lock"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/table-width.csv"))
    cli.add_argument("--history-only", action="store_true")
    run(cli.parse_args())
