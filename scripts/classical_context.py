"""Isolate lines at fixed pixel coordinates and compare with the same native reader."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from classical_audit import save_table, validate
from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import line_canvas, printed_words
from ocr_mech.metrics import classical_trial


def run(args):
    cfg = load_config(args.config)
    root, model = args.root, args.model
    validate(root, "transfer")
    folder = root / "isolated" / model
    original = root / "reads" / model / "native"
    spec = job.model_spec(cfg, model, args.device)
    if job.read(original / "settings.json")["spec"] != spec:
        raise ValueError("Changed native reader")
    job.settings(
        folder,
        {"spec": spec, "code": job.files([__file__, line_canvas.__file__, printed_words.__file__])},
    )
    ctx = None
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    observations, local, unique = [], {}, set()
    rows = job.roster(root, Path(cfg["bench_root"]), "transfer")
    count = truncated = 0

    def observe(im):
        nonlocal ctx
        if ctx is None:
            ctx = job.reader(cfg, model, args.device)
        return job.observe(ctx, im, limit)

    for i, row in enumerate(rows, 1):
        base = job.record(original, row)
        lines = []
        for canvas in line_canvas.keep_rows(job.image_of(row)):
            key = job.fingerprint([canvas.size, sha256(canvas.tobytes()).hexdigest()])
            unique.add(key)
            count += 1
            res = job.record(folder, {"sha256": key}, lambda im=canvas: observe(im))
            if res["grid"] != base["grid"]:
                raise ValueError("Grid changed")
            truncated += int(res["truncated"])
            lines.append(res["pred"])
        pp6 = job.record(root / "pp6", row)
        if len(lines) != pp6["calls"]:
            raise ValueError("Changed line detector")
        texts = {"native": base["pred"], "pp6": pp6["pred"], "isolated": "\n".join(lines)}
        local[row["sample_id"]] = texts
        observations.append((row, classical_trial.measure(row, texts, {}, None)))
        if i % 50 == 0 or i == len(rows):
            print(model, i, len(unique), count, truncated, flush=True)

    job.save(folder / "predictions.json", {"texts": local, "truncated": truncated, "calls": count})
    save_table(
        folder / "scores.csv", list(classical_trial.aggregate(observations, model, "transfer"))
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", default="paddle18", choices=["paddle18", "paddle16"])
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--device", default="cuda:0")
    run(cli.parse_args())
