"""Record two word paths on three pixel interventions without reading any annotations."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from classical_evidence import evidence
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import ink_candidates as candidates
from ocr_mech.interventions import word_branches


def draft(root, source, model, split, rows, archive):
    cached = None
    if source != "native":
        cached = job.read(archive / "final-audit" / split / f"{model}.json")
    for row in rows:
        if cached is not None:
            text = cached[row["sample_id"]]["texts"][source]
            truncated = False
        else:
            info = job.record(root / "reads" / model / "native", row)
            text, truncated = info["pred"], info["truncated"]
        yield row, text, truncated


def branch_record(folder, row, source, edit, generate=None):
    identity = {
        "image": row["sha256"],
        "source": source,
        "edit": {k: edit[k] for k in ("start", "old", "new", "box")},
        "settings": job.digest(folder / "settings.json"),
    }
    key = job.fingerprint(identity)
    return job.checkpoint(folder / key[:2] / f"{key}.json", identity, generate)


def run(args):
    cfg = load_config(args.config)
    folder = args.root / args.output / args.model
    spec = job.model_spec(cfg, args.model, args.device)
    job.settings(folder, {"spec": spec, "code": job.files([word_branches.__file__])})
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    ctx = None
    for split in args.splits:
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        count, skipped = 0, 0
        for row, text, capped in draft(
            args.root, args.source, args.model, split, rows, args.archive
        ):
            obs = evidence(args.root / args.strips, row["sha256"], text)
            pool = candidates.choose(obs, "pool")
            if not pool or capped:
                continue
            candidates.apply(text, pool)
            image = job.image_of(row)

            def replay(edit, image=image, text=text):
                nonlocal ctx
                if ctx is None:
                    ctx = job.reader(cfg, args.model, args.device)
                start = perf_counter()
                i = edit["start"]
                tail = text[i + len(edit["old"]) :]
                out = word_branches.compare(ctx, image, text[:i], edit, tail, limit)
                return dict(**out, seconds=perf_counter() - start)

            for edit in pool:
                result = branch_record(folder, row, text, edit, lambda e=edit, f=replay: f(e))
                skipped += "skipped" in result
                count += 1
                if count % 40 == 0:
                    print(args.model, split, count, skipped, flush=True)
        print(args.model, split, "done", count, "skipped", skipped, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--model", default="paddle18", choices=["paddle16", "paddle18", "ovis"])
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--source", choices=["native", "baseline", "checked"], default="native")
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--strips", default="spans")
    cli.add_argument("--output", default="paired")
    run(cli.parse_args())
