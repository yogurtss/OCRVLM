"""Break down the predeclared transfer predictions by position and token length."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from classical_audit import save_table, validate
from classical_branches import branch_record
from classical_evidence import evidence

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import ink_candidates
from ocr_mech.metrics import classical_diagnostics as checks


def main(args):
    root = args.root
    validate(root, "transfer")
    rows = job.roster(root, None, "transfer")
    positions, proposals, breakdown = [], [], []
    for model in ("paddle18", "paddle16"):
        path = root / "transfer-scores" / f"transfer-{model}.json"
        base = job.read(path)
        if base["inputs"] != [r["sha256"] for r in rows]:
            raise ValueError("Unexpected transfer pages")
        texts = base["texts"]
        for folder in args.include:
            path = {
                "continue": root / "continue" / model / "transfer.json",
                "vote": root / "transfer-vote" / f"transfer-{model}.json",
                "isolated": root / "isolated" / model / "predictions.json",
            }[folder]
            extra = job.read(path)["texts"]
            if set(extra) != set(texts):
                raise ValueError("Different auxiliary pages")
            for k, record in extra.items():
                for name, value in record.items():
                    if texts[k].setdefault(name, value) != value:
                        raise ValueError(f"Mismatched {name} on {k}")
        positions.extend(checks.location_pairs(rows, texts, model))
        tally = defaultdict(Counter)
        omitted = defaultdict(Counter)
        for row in rows:
            source = texts[row["sample_id"]]["native"]
            obs = evidence(root / "spans", row["sha256"], source)
            omitted[row["delta"]].update(checks.omissions(row, texts[row["sample_id"]], obs))
            gaps = {w["start"] for w in obs["words"] if w.get("recovered")}
            for edit in ink_candidates.choose(obs, "pool"):
                scores = branch_record(root / "paired" / model, row, source, edit)
                checks.account(tally, source, row["gt"], edit, scores, edit["start"] in gaps)
        if tally["all", "pool"]["attempts"] != base["counts"]["attempts"]:
            raise ValueError("Different candidate count")
        for (group, method), scores in tally.items():
            proposals.append(dict(model=model, group=group, method=method, **scores))
        keys = ("not_one_edit", "unmatched", "absent", "filtered", "declined", "fixed")
        for delta, counts in sorted(omitted.items()):
            breakdown.append(
                dict(
                    model=model,
                    delta=delta,
                    missed=sum(counts.values()),
                    **{k: counts[k] for k in keys},
                )
            )
    save_table(args.out / "positions.csv", positions)
    save_table(args.out / "proposals.csv", proposals)
    save_table(args.out / "omissions.csv", breakdown)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--out", type=Path, default=Path("runs/classical/diagnostics"))
    cli.add_argument("--include", nargs="+", choices=["continue", "vote", "isolated"], default=[])
    main(cli.parse_args())
