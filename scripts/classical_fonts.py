"""Post-hoc template coverage diagnostic. Use two fifth fonts, the same images and draft."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from classical_audit import Results, save_table, validate
from classical_branches import branch_record
from classical_evidence import evidence
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import ink_candidates, visual_decode
from ocr_mech.metrics.classical_diagnostics import font_effects
from ocr_mech.metrics.classical_trial import MODELS


def banks(root):
    base = job.read(root / "spans/settings.json")
    yield "original", root / "spans"
    for name, sha in (
        ("tahoma", "9af03d4ad44a3b413d92f7de48b94aa7cc8a1471a75d498406eae837f62ee1d1"),
        (
            "bahnschrift",
            job.read("configs/datasets/classical_insert.lock.json")["fonts"]["bahnschrift.ttf"],
        ),
    ):
        folder = root / ("font-" + name)
        if job.read(folder / "settings.json") != dict(base, fonts=[*base["fonts"], sha]):
            raise ValueError(f"Expected exactly one additional template {name}")
        yield name, folder


def compare(reader, row, draft, observation):
    text = draft["pred"]

    def replay(history, edit, tail):
        if history + edit["old"] + tail != text:
            raise ValueError("Unexpected history")
        return branch_record(reader.folder, row, text, edit)

    for method in ("guided", "no_mask"):
        yield (
            method,
            visual_decode.search(
                reader.ctx, None, draft, observation, reader.limit, method, replay=replay
            ),
        )


def run(args):
    root = args.root
    validate(root, "insert")
    cfg = load_config(args.config)
    rows = job.roster(root, None, "insert")
    totals = defaultdict(Counter)
    for model in MODELS:
        reader = Results(args, cfg, model, "insert")
        ref = job.read(root / "insert-scores" / f"insert-{model}.json")["texts"]
        for bank, folder in banks(root):
            local = {}
            for row in rows:
                key = row["sample_id"]
                _, draft = reader.references(row)
                source = draft["pred"]
                if source != ref[key]["native"]:
                    raise ValueError("Changed draft")
                obs = evidence(folder, row["sha256"], source)
                pool = ink_candidates.choose(obs, "pool")
                results = dict(compare(reader, row, draft, obs))
                local[key] = results
                for method, outcome in results.items():
                    if bank == "original" and outcome["pred"] != ref[key][method]:
                        raise ValueError("Different original decision")
                    stats = font_effects(source, row["gt"], pool, outcome)
                    face = (obs["layout"] or {}).get("face")
                    stats.update(arial=int(face == 2), fifth=int(face == 4))
                    totals[model, row["face"], bank, method].update(stats)
            job.save(args.out / f"{bank}-{model}.json", local)
    save_table(
        args.out / "fonts.csv",
        [
            dict(model=m, face=f, bank=b, method=method, **v)
            for (m, f, b, method), v in totals.items()
        ],
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--out", type=Path, default=Path("runs/classical/diagnostics"))
    cli.set_defaults(views=False, static=False)
    run(cli.parse_args())
