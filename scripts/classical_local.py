"""Isolate the effect of a two-edit local fallback on refused PP6 cross-checks."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from classical_audit import Results, save_table, validate
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import classical_local, classical_vote, word_branches
from ocr_mech.metrics import classical_trial as scoring
from ocr_mech.metrics import registered_edit
from ocr_mech.metrics.printed_pairs import normalize


def evaluate(args, cfg, bank, split, model):
    root = args.root
    validate(root, split)
    reader = Results(args, cfg, model, split)
    base = "mini" if split in ("lock", "dev") else split
    reads = job.read(root / f"{base}-vote" / f"{split}-{model}.json")["texts"]
    pages = job.roster(root, Path(cfg["bench_root"]), split)
    totals = Counter()
    stats = []
    results = {}
    for row in pages:
        key = row["sample_id"]
        prev = reads[key]
        refs, draft = reader.references(row)
        if any(prev[k] != refs[k] for k in ["native", "pp6"]):
            raise ValueError("Mismatched readers")
        old, other = prev["native"], prev["pp6"]
        protected = prev["pp6_protect"]
        texts = {k: prev[k] for k in ("native", "pp6", "pp6_protect")}
        texts.update(relax=protected, local_confirm=protected)
        if normalize(old) == normalize(other):
            group = "agree"
        elif draft["truncated"] or not classical_vote.disagreements(old, other):
            group = "blocked"
        else:
            group = "eligible"
        totals[group] += 1
        if group == "blocked":
            if row["source"] == "printed":
                totals["blocked_native_errors"] += scoring.errors(row["gt"], old)
                totals["blocked_pp6_errors"] += scoring.errors(row["gt"], other)
            if not draft["truncated"]:
                options = classical_local.inspect(job.image_of(row), old, other, bank)
                totals["options"] += len(options)
                totals["fitted"] += sum("fit" in opt for opt in options)
                for name, confirm in (("relax", False), ("local_confirm", True)):
                    pred = classical_local.apply(old, options, confirm)
                    ids = word_branches.enc(reader.ctx, pred)
                    if ids and len(ids) < reader.limit:
                        texts[name] = pred
        stats.append((row, scoring.measure(row, texts, {}, reader.notes.get(key))))
        results[key] = texts
    job.save(args.out / f"{split}-{model}.json", {"texts": results, "counts": dict(totals)})
    print(model, split, dict(totals), flush=True)
    return list(scoring.aggregate(stats, model, split)), dict(split=split, model=model, **totals)


def main(args):
    cfg = load_config(args.config)
    if [job.digest(f) for f in args.fonts] != job.read(
        "configs/datasets/classical_pairs.lock.json"
    )["templates"]:
        raise ValueError("Changed templates")
    bank = registered_edit.Registered(args.fonts)
    rows, counts = [], []
    for split in args.splits:
        for model in scoring.MODELS:
            data, total = evaluate(args, cfg, bank, split, model)
            rows.extend(data)
            counts.append(total)
    save_table(args.out / "scores.csv", rows)
    save_table(args.out / "limits.csv", counts)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fonts", type=Path, nargs=4, required=True)
    cli.add_argument("--splits", nargs="+", required=True)
    cli.set_defaults(views=False, static=True)
    main(cli.parse_args())
