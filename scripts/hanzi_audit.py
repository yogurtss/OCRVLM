"""Score the fixed Chinese comparisons and exploratory three-reader voting."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from classical_audit import save_table, validate

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import hanzi_vote
from ocr_mech.metrics import hanzi_trial


def audit(root, model):
    validate(root, "hanzi")
    lock = job.read("configs/datasets/hanzi_lines.lock.json")
    if job.digest(root / "pages" / "hanzi.jsonl") != lock["manifest"]:
        raise ValueError("Unexpected line set")
    folder = root / "hanzi"
    if job.read(folder / "template" / "settings.json")["fonts"] != lock["templates"]:
        raise ValueError("Changed Chinese fonts")
    for f, h in lock["code"].items():
        if job.digest(f) != h:
            raise ValueError("Changed algorithm")
    rows = job.roster(root, None, "hanzi")
    predictions = {}
    tally = Counter()
    for row in rows:
        vl = job.record(root / "reads" / model / "native", row)
        pp6 = job.record(folder / "pp6", row)["pred"]
        blind = job.record(folder / "template", row)["pred"]
        trial = job.record(folder / model, row)
        preds = dict(native=vl["pred"], pp6=pp6, blind=blind, **trial["texts"])
        preds["vote"] = hanzi_vote.select(vl["pred"], pp6, blind)
        predictions[row["sample_id"]] = preds
        tally.update(
            capped=int(vl["truncated"]),
            tries=len(trial["edits"]),
            skipped=sum("skipped" in s for s in trial["scores"]),
            extended=sum(s.get("extra", 0) > 0 for s in trial["scores"]),
            mismatched=int(len(vl["pred"]) != len(blind)),
        )
    job.save(folder / (model + ".json"), {"texts": predictions, "counts": dict(tally)})
    print(model, dict(tally))
    return hanzi_trial.aggregate([(r, predictions[r["sample_id"]]) for r in rows], model)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    cli.add_argument("--out", type=Path, default=Path("runs/classical/hanzi/scores.csv"))
    args = cli.parse_args()
    save_table(args.out, [r for m in args.models for r in audit(args.root, m)])
