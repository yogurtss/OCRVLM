#!/usr/bin/env python3
"""Test a label-free reread of repeated words against equal-length off-site controls."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
import gc
from pathlib import Path

import torch
from transformers import AutoTokenizer

import benchmark_checked_mini as bench
import probe_print_transfer as printed
import probe_repeated_spelling as crossed
import read_repeated_words as reader
from audit_checked_mini import adjusted
from probe_spaced_blocks import memo
from run_hncd_config import load_config
from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.metrics import history_recode, repeated_words as rules
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.report.evidence_tables import MODELS, write_table


SOURCES = {"blocks": "repeated-spelling", "type": "print-transfer", "lock": "checked-direct", "dev": "checked-dev"}
CASES = ("OX", "XO", "OO", "XX")


def population(args, cfg, inputs):
    stage = args.stage
    base = args.root/SOURCES[stage]
    bench_root = Path(cfg["bench_root"])
    design = {}
    if stage in ("lock", "dev"):
        rows, cases = bench.roster(bench_root, inputs, stage)
        for row, c in zip(rows, cases, strict=True):
            if c.kind == "paragraph":
                design[c.key] = (row, {c.key: (c.path, f"checked/{c.index:03d}.json")})
    elif stage == "blocks":
        for s in crossed.roster(bench_root, base, True, inputs):
            design[s["key"]] = (s, {code: (p, p.stem+".json") for code, p in s["paths"].items()})
    else:
        opts = Namespace(output=base, fonts=args.fonts, cached=True, model=None, plan=False)
        for s in printed.roster(opts, inputs):
            fields = {}
            for code in CASES:
                p = Path(s["paths"][code[0]]["repeat_"+code[1]])
                fields[code] = (p, p.stem+".json")
            design[str(len(design))] = (s, fields)
    if len(design) != dict(blocks=30, type=48, lock=216, dev=224)[stage]:
        raise ValueError("Missing page")
    if stage in ("blocks", "type") and any(set(p) != set(CASES) for _, p in design.values()):
        raise ValueError("Incomplete printed combinations")
    return design


def sources(args, model, design, inputs):
    folder = args.root/SOURCES[args.stage]
    mini = args.stage in ("lock", "dev")
    note = folder/("scores.inputs.json" if mini else "inputs.json")
    receipt = read(note)
    inputs[str(note)] = digest(note)
    if mini and (receipt["split"] != args.stage or receipt["revisions"] != REVISIONS
                 or digest(folder/"scores.csv") != receipt["output"]):
        raise ValueError("Mini scoring protocol differs")
    cfg = folder/model/"settings.json"
    inputs[str(cfg)] = digest(cfg)
    if inputs[str(cfg)] != receipt["inputs"][str(cfg)]:
        raise ValueError("Stale reader settings")
    items = []
    for key, (_, cases) in design.items():
        for code, (p, f) in cases.items():
            path = folder/model/f
            inputs[str(path)] = digest(path)
            z = read(path)
            ids, out = z["identity"], z["result"]
            if (inputs[str(path)] != receipt["inputs"][str(path)] or z["digest"] != bench.direct.fingerprint(out)
                    or digest(p) != ids["image"] or digest(p) != inputs[str(p)]
                    or ids.get("settings", ids.get("config")) != inputs[str(cfg)]):
                raise ValueError(f"Unverified single-model transcription {path}")
            if mini and (ids["key"] != key or ids["scope"] != "paragraph"):
                raise ValueError("Not the requested paragraph")
            original = out["texts"]["raw"] if args.stage == "type" else out["original"]
            items.append((key, code, p, original))
    return items


def predict(args, cfg, design, model, inputs):
    items = sources(args, model, design, inputs)
    tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    home = args.output/args.stage/model
    note = home/"settings.json"
    files = (reader, reader.history, rules, history_recode, printed, crossed)
    code = {str(p): digest(p) for p in [__file__, *(f.__file__ for f in files)]}
    settings = dict(stage=args.stage, code=code, base=bench.direct.protocol(cfg, model, args.device))
    if not args.plan:
        if not args.cached and not note.exists():
            save(note, settings)
        if read(note) != settings:
            raise ValueError("Changed runtime")
        inputs[str(note)] = digest(note)
        inputs.update(code)
    ctx = None
    answers = {}
    summary = Counter(pages=0, active=0, repeated=0, aligned=0, seen=0, unsupported=0,
                      queries=0, confirmed=0, matched_mask=0, matched_split=0, generated=0, mask_checks=0)
    for j, (key, case, path, raw) in enumerate(items):
        if (key, case) in answers:
            raise ValueError("Duplicate page")
        planned = rules.plan(tok, raw, limit)
        summary.update(pages=1, active=bool(planned["queries"]), repeated=planned["repeated"],
                       aligned=planned["aligned"], seen=len(planned["queries"]),
                       unsupported=planned["status"] != "ok")
        if args.plan:
            continue
        memo_path = home/f"{j:03d}.json"
        identity = dict(settings=inputs[str(note)], image=inputs[str(path)], original=bench.direct.fingerprint(raw),
                        plan=bench.direct.fingerprint(planned))
        if ctx is None and planned["queries"] and not args.cached and not memo_path.exists():
            ctx = line_context(cfg["models"][model], cfg["runtime"], args.device)
            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                raise ValueError("Expected a frozen model")

        def run():
            if planned["queries"]:
                return reader.reread(ctx, path, raw, limit)
            return dict(plan=planned, answers=[], masked_layers_tested=0, **rules.revise(tok, raw, planned, [], limit))

        reading = memo(memo_path, identity, run, args, inputs)
        values = rules.revise(tok, raw, planned, reading["answers"], limit)
        if (reading["plan"] != planned or reading["stats"] != values["stats"]
                or reading["results"] != values["results"]
                or bool(planned["queries"]) != bool(reading["masked_layers_tested"])):
            raise ValueError("Disagreement in replay")
        summary.update(values["stats"])
        summary.update(mask_checks=reading["masked_layers_tested"])
        answers[key, case] = values["results"]
        if (j+1) % 20 == 0:
            print(model, args.stage, j+1, "of", len(items), flush=True)
    print(model, args.stage, summary, flush=True)
    if not args.plan and summary["seen"] != summary["queries"]:
        raise ValueError("Missing readings")
    return answers, dict(model=model, stage=args.stage, **summary)


def positioned(stage, row, texts):
    if stage == "blocks":
        forms = crossed.scoring.forms(row["span"])
        labels = {case: crossed.scoring.align(txt, forms, row["anchors"])["at"] for case, txt in texts.items()}
    else:
        r = row["record"]
        labels = {}
        for case, text in texts.items():
            positions = []
            for t in ("line", "last"):
                w = printed.study.pair.target(text, printed.study.anchors(r[t]))
                positions.append({r["normal"]: "O", r["altered"]: "X"}.get(w, "?"))
            labels[case] = "".join(positions)
    stats = dict(pages=1, mixed=int(labels["OX"] == "OX" and labels["XO"] == "XO"),
                 all_four=int(all(k == v for k, v in labels.items())))
    for k, value in labels.items():
        stats["last_"+k] = int(value[-1] == k[-1])
        stats["first_"+k] = int(value[0] == k[0])
        stats["right_"+k] = int(value == k)
        stats["missing_"+k] = int("?" in value)
    if stage == "type":
        metrics = printed.study
        stats["edits"] = 0
        stats["chars"] = 0
        for case, text in texts.items():
            gold = metrics.transcript(r, case[0], "repeat_"+case[1])
            stats["edits"] += metrics.distance(gold, metrics.pair.normalize(text))
            stats["chars"] += len(gold)
    return stats


def position_scores(stage, design, answers, model):
    by_method, rows = {}, []
    for method in rules.ROUTES:
        groups = defaultdict(Counter)
        for key, (row, images) in design.items():
            readings = {k: answers[key, k][method]["pred"] for k in images}
            group = row["page"]
            groups[group].update(positioned(stage, row, readings))
        if len(groups) != (30 if stage == "blocks" else 24):
            raise ValueError("Missing group")
        by_method[method] = groups
        totals = Counter()
        for g in groups.values():
            totals.update(g)
        changed = sum(bool(v[method]["edits"]) for v in answers.values())
        edits = sum(len(v[method]["edits"]) for v in answers.values())
        rows.append(dict(stage=stage, model=model, method=method, changed=changed, letters=edits, **totals))
    before, after = [by_method[k] for k in ("baseline", rules.PRIMARY)]
    tests = []
    for endpoint in ("last_OX", "right_OO"):
        delta = [after[k][endpoint]-v[endpoint] for k, v in before.items()]
        tests.append(dict(stage=stage, model=model, endpoint=endpoint, method=rules.PRIMARY,
                          groups=len(delta), positive=sum(d > 0 for d in delta),
                          negative=sum(d < 0 for d in delta), net=sum(delta), exact=exchange(delta)))
    return rows, tests


def score_mini(stage, design, answers, model, pair):
    groups = defaultdict(list)
    for row, _ in design.values():
        groups[row["source"], "paragraph"].append(row)
    if len(groups) != 4:
        raise ValueError("Expected four paragraph sources")
    for method in rules.ROUTES[1:]:
        data = {key: dict(original=v["baseline"]["pred"], spaced=v["baseline"]["pred"],
                          pred=v[method]["pred"], pp6=0) for (key, _), v in answers.items()}
        for k, samples in groups.items():
            r, = bench.summarize({k: samples}, data, model, pair)
            direct = {k: v for k, v in r.items() if not k.startswith("vs_spaced_")
                      and k not in ("spaced", "method", "pp6_forwards", "exact")}
            direct.update(letters=sum(len(answers[row["sample_id"], row["sample_id"]][method]["edits"])
                                      for row in samples))
            main = method == rules.PRIMARY
            yield dict(stage=stage, method=method, primary=main, **direct,
                       p=float(r["exact"]) if main else None)


def run(args):
    cfg = load_config(args.config)
    inputs = {str(args.config): digest(args.config)}
    torch.manual_seed(cfg["seed"])
    mini = args.stage in ("lock", "dev")
    roster = population(args, cfg, inputs)
    pair = upstream_pairs(args.upstream_root) if mini and not args.plan else None
    scores, tests, audits = [], [], []
    for model in MODELS:
        outputs, receipt = predict(args, cfg, roster, model, inputs)
        if not args.plan:
            audits.append(receipt)
            if mini:
                scores.extend(score_mini(args.stage, roster, outputs, model, pair))
            else:
                a, b = position_scores(args.stage, roster, outputs, model)
                scores.extend(a)
                tests.extend(b)
        gc.collect()
        if not (args.plan or args.cached) and args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if args.plan:
        return
    tables = dict(scores=scores, audit=audits)
    if mini:
        family = [r for r in scores if r["primary"]]
        if len(family) != 12 or len(scores) != 96:
            raise ValueError("Incorrect mini comparison count")
        for r, h in zip(family, holm([r["p"] for r in family]), strict=True):
            r["p_holm"] = h
    else:
        tables["tests"] = list(adjusted(tests, 6))
    out = {}
    for k, rows in tables.items():
        path = args.output/args.stage/(k+".csv")
        print(write_table(rows, path), path)
        out[k] = digest(path)
    save(args.output/args.stage/"inputs.json", dict(inputs=inputs, outputs=out))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/repeated-words"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--stage", choices=tuple(SOURCES), required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--fonts", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true")
    group.add_argument("--cached", action="store_true")
    run(cli.parse_args())
