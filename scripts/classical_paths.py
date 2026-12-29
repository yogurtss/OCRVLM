"""Check the same spelling candidates with the actual generated token history."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from classical_audit import save_table, validate
from classical_branches import branch_record
from classical_evidence import evidence
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import generated_paths, ink_candidates, visual_decode, word_branches
from ocr_mech.metrics.classical_trial import errors


def candidates(root, model, split, row, text):
    if split == "hanzi":
        res = job.record(root / "hanzi" / model, row)
        return list(zip(res["edits"], res["scores"], strict=True))
    obs = evidence(root / "spans", row["sha256"], text)
    edits = ink_candidates.choose(obs, "pool")
    return [(e, branch_record(root / "paired" / model, row, text, e)) for e in edits]


def compare(ctx, row, draft, pairs, counts, limit):
    source = draft["pred"]
    decisions = {name: [] for name in ("guided", "raw_guided", "lm", "raw_lm")}
    trace = []
    counts.update(pages=1, noncanonical=int(draft["ids"] != word_branches.enc(ctx, source)))
    for edit, original in pairs:
        if "skipped" in original:
            counts.update(skipped=1)
            continue
        status, paths = generated_paths.paths(ctx, draft, edit, original.get("extra", 0), limit)
        counts[status] += 1
        counts["attempts"] += 1
        if status == "same":
            raw = original
        elif status == "different":
            raw = generated_paths.scores(ctx, job.image_of(row), edit, paths, original)
        else:
            raw = {"skipped": status}
        if status != "same":
            trace.append({"edit": edit, "canonical": original, "actual": raw})
        for name in ("guided", "lm"):
            before = visual_decode.accepts(edit, original, name)
            after = visual_decode.accepts(edit, raw, name)
            counts[name + "_flips"] += int(before != after)
            if before:
                decisions[name].append(edit)
            if after:
                decisions["raw_" + name].append(edit)
    texts = {
        name: visual_decode.finish(ctx, source, edits, limit)["pred"]
        for name, edits in decisions.items()
    }
    return texts, trace


def evaluate(args, cfg, model, ctx, split):
    root = args.root
    validate(root, split)
    rows = job.roster(root, Path(cfg["bench_root"]), split)
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    if split == "hanzi":
        ref = root / "hanzi" / f"{model}.json"
    else:
        ref = root / f"{split}-scores" / f"{split}-{model}.json"
    old = job.read(ref)["texts"]
    counts, cases = Counter(), {}
    for row in rows:
        key = row["sample_id"]
        draft = job.record(root / "reads" / model / "native", row)
        pairs = [] if draft["truncated"] else candidates(root, model, split, row, draft["pred"])
        texts, changes = compare(ctx, row, draft, pairs, counts, limit)
        for mode in ("guided", "lm"):
            if texts[mode] != old[key][mode]:
                raise ValueError("Canonical token check does not reproduce the earlier method")
        if changes:
            cases[key] = {"changes": changes, "texts": texts}
        for name, text in texts.items():
            counts[name + "_errors"] += errors(row["gt"], text)
    job.save(args.out / f"{split}-{model}.json", cases)
    print(model, split, dict(counts), flush=True)
    return dict(model=model, split=split, **counts)


def main(args):
    cfg = load_config(args.config)
    summary = []
    for model in args.models:
        setting = job.read(args.root / "reads" / model / "native" / "settings.json")
        if job.model_spec(cfg, model, args.device) != setting["spec"]:
            raise ValueError("Different original reader")
        ctx = job.reader(cfg, model, args.device)
        for split in args.splits:
            summary.append(evaluate(args, cfg, model, ctx, split))
        del ctx
    save_table(args.out / "scores.csv", summary)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--out", type=Path, default=Path("runs/classical/paths"))
    cli.add_argument("--models", nargs="+", default=["paddle18", "paddle16"])
    cli.add_argument("--splits", nargs="+", default=["transfer", "hanzi"])
    cli.add_argument("--device", default="cuda:0")
    main(cli.parse_args())
