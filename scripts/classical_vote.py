"""Compare same-crop reads and pixel checks of one-edit disagreements between readers."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from classical_audit import Results, save_table, validate
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import classical_vote, visual_decode
from ocr_mech.metrics import classical_trial as scoring
from ocr_mech.metrics import registered_edit


def score(args, cfg, bank, split, model):
    reader = Results(args, cfg, model, split)
    rows = job.roster(args.root, Path(cfg["bench_root"]), split)
    folder = args.root / "line-reads" / model
    if args.lines and (
        job.read(folder / "settings.json")["spec"]
        != job.read(reader.reads / "native" / "settings.json")["spec"]
    ):
        raise ValueError("Changed VLM")
    outputs = {}
    stats = []
    counts = Counter()
    for row in rows:
        texts, draft = reader.references(row)
        if args.lines:
            info = job.record(folder, row)
            texts["lines"] = info["pred"]
            counts.update(capped=int(info["truncated"]), calls=info["calls"])
        image = job.image_of(row)
        source = texts["native"]
        for name in ("pp6", "lines") if args.lines else ("pp6",):
            edits = (
                []
                if draft["truncated"]
                else classical_vote.verify(image, source, texts[name], bank)
            )
            counts[name + "_tried"] += len(edits)
            counts[name + "_matched"] += sum("fit" in e for e in edits)
            for rule in classical_vote.RULES:
                accepted = [e for e in edits if classical_vote.accept(e, rule)]
                out = visual_decode.finish(reader.ctx, source, accepted, reader.limit)
                texts[name + "_" + rule] = out["pred"]
        key = row["sample_id"]
        outputs[key] = texts
        stats.append((row, scoring.measure(row, texts, {}, reader.notes.get(key))))
    job.save(args.out / f"{split}-{model}.json", {"texts": outputs, "counts": dict(counts)})
    print(model, split, dict(counts), flush=True)
    return scoring.aggregate(stats, model, split)


def main(args):
    cfg = load_config(args.config)
    if [job.digest(p) for p in args.fonts] != job.read(
        "configs/datasets/classical_pairs.lock.json"
    )["templates"]:
        raise ValueError("Use the four fixed templates")
    bank = registered_edit.Registered(args.fonts)
    summary = []
    for split in args.splits:
        validate(args.root, split)
        for model in args.models:
            summary.extend(score(args, cfg, bank, split, model))
    save_table(args.out / "scores.csv", summary)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    cli.add_argument("--fonts", type=Path, nargs=4, required=True)
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--lines", action="store_true")
    cli.set_defaults(static=True, views=False)
    main(cli.parse_args())
