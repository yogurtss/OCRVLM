"""Replay accepted edits using fresh histories and matched free continuations."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from classical_audit import Results, save_table, validate
from classical_branches import branch_record
from classical_evidence import evidence
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.experiments import classical_continue as experiment
from ocr_mech.metrics import classical_trial as scoring


def collect(ctx, reader, folder, row):
    refs, draft = reader.references(row)
    source = draft["pred"]
    obs = evidence(reader.root / "spans", row["sha256"], source)
    identity = {
        "image": row["sha256"],
        "draft": draft,
        "settings": job.digest(folder / "settings.json"),
    }
    key = job.fingerprint(identity)

    def replay(history, edit, tail):
        if source != history + edit["old"] + tail:
            raise ValueError("Unmatched cached history")
        return branch_record(reader.folder, row, source, edit)

    def generate():
        image = job.image_of(row)
        return experiment.compare_histories(ctx, image, draft, obs, reader.limit, replay)

    res = job.checkpoint(folder / key[:2] / (key + ".json"), identity, generate)
    texts = {"native": source, "pp6": refs["pp6"], **res["texts"]}
    return res["counts"], texts


def main(args):
    cfg = load_config(args.config)
    folder = args.root / "continue" / args.model
    marker = args.root / "paired" / args.model / "settings.json"
    if job.read(marker)["spec"] != job.model_spec(cfg, args.model, args.device):
        raise ValueError("Changed branch reader")
    job.settings(
        folder,
        {
            "paired": job.digest(marker),
            "spans": job.digest(args.root / "spans" / "settings.json"),
            "code": job.files([experiment.__file__]),
        },
    )
    ctx = job.reader(cfg, args.model, args.device)
    for split in args.splits:
        validate(args.root, split)
        reader = Results(args, cfg, args.model, split)
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        counts, observations, texts = Counter(), [], {}
        for i, row in enumerate(rows, 1):
            key = row["sample_id"]
            tally, texts[key] = collect(ctx, reader, folder, row)
            counts.update(tally)
            scores = scoring.measure(row, texts[key], {}, reader.notes.get(key))
            observations.append((row, scores))
            if i % 50 == 0 or i == len(rows):
                print(args.model, split, i, dict(counts), flush=True)
        job.save(folder / f"{split}.json", {"texts": texts, "counts": dict(counts)})
        save_table(
            folder / f"{split}.csv", list(scoring.aggregate(observations, args.model, split))
        )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--model", choices=["paddle18", "paddle16"], default="paddle18")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.set_defaults(static=False, views=False)
    main(cli.parse_args())
