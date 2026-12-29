"""Audit a width-based search for repeated letters on all English paragraphs."""

from argparse import ArgumentParser
from pathlib import Path

from classical_audit import Results, save_table, validate
from classical_branches import branch_record
from classical_evidence import evidence
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import glyph_doubles, visual_decode
from ocr_mech.metrics import classical_trial as scoring
from ocr_mech.metrics import registered_edit


def audit_page(reader, row, bank, reference):
    texts, draft = reader.references(row)
    source = texts["native"]
    obs = evidence(reader.root / "spans", row["sha256"], source)

    def replay(history, edit, tail):
        if history + edit["old"] + tail != source:
            raise ValueError("Different original history")
        return branch_record(reader.folder, row, source, edit)

    out = visual_decode.search(reader.ctx, None, draft, obs, reader.limit, replay=replay)
    if out["pred"] != reference["guided"]:
        raise ValueError("Unexpected previous pass")
    accepted = out["edits"]
    extra = (
        [] if out["refused"] else glyph_doubles.additions(job.image_of(row), obs, accepted, bank)
    )
    texts = {k: texts[k] for k in ("native", "pp6")}
    texts["guided"] = out["pred"]
    edits = {"guided": accepted}
    for method in ("double", "double_strict"):
        kept = (
            extra if method == "double" else [e for e in extra if e["robust"] and e["ink"] >= 0.90]
        )
        new = sorted([*accepted, *kept], key=lambda e: e["start"])
        result = visual_decode.finish(reader.ctx, source, new, reader.limit)
        edits[method] = accepted if result["refused"] else new
        texts[method] = out["pred"] if result["refused"] else result["pred"]
    return texts, edits


def main(args):
    if [job.digest(f) for f in args.fonts] != job.read(
        "configs/datasets/classical_pairs.lock.json"
    )["templates"]:
        raise ValueError("Changed templates")
    bank = registered_edit.Registered(args.fonts)
    cfg = load_config(args.config)
    summary = []
    for split in args.splits:
        validate(args.root, split)
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        base = "mini" if split in ("lock", "dev") else split
        for model in scoring.MODELS:
            reader = Results(args, cfg, model, split)
            reference = job.read(args.root / f"{base}-scores" / f"{split}-{model}.json")["texts"]
            data, stats = {}, []
            for row in rows:
                key = row["sample_id"]
                texts, edits = audit_page(reader, row, bank, reference[key])
                data[key] = texts
                stats.append((row, scoring.measure(row, texts, edits, reader.notes.get(key))))
            summary.extend(scoring.aggregate(stats, model, split))
            job.save(args.out / f"{split}-{model}.json", {"texts": data})
            print(model, split, len(data), flush=True)
    save_table(args.out / "scores.csv", summary)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--out", type=Path, default=Path("runs/classical/doubles"))
    cli.add_argument("--splits", nargs="+", default=["transfer", "flow", "lock", "dev"])
    cli.add_argument("--fonts", type=Path, nargs=4, required=True)
    cli.set_defaults(views=False, static=False)
    main(cli.parse_args())
