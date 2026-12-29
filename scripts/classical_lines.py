"""Give the frozen VLM the exact line crops that were used by PP6 on new paragraphs."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from run_hncd_config import load_config

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import printed_words


def collect(args):
    cfg = load_config(args.config)
    folder = args.root / "line-reads" / args.model
    spec = job.model_spec(cfg, args.model, args.device)
    job.settings(folder, {"spec": spec, "code": job.files([__file__, printed_words.__file__])})
    ctx = None
    limit = cfg["runtime"]["max_new_tokens"]["text"]

    def read(crop):
        nonlocal ctx
        if ctx is None:
            ctx = job.reader(cfg, args.model, args.device)
        return job.observe(ctx, crop, limit)

    def transcribe(image):
        lines = []
        for _, _, crop in printed_words.panels(image):
            key = job.fingerprint([crop.mode, crop.size, sha256(crop.tobytes()).hexdigest()])
            identity = {"pixels": key, "settings": job.digest(folder / "settings.json")}
            line = job.checkpoint(
                folder / "crops" / (key + ".json"), identity, lambda im=crop: read(im)
            )
            lines.append((key, line))
        return {
            "pred": "\n".join(line["pred"] for _, line in lines),
            "calls": len(lines),
            "crops": [key for key, _ in lines],
            "truncated": any(line["truncated"] for _, line in lines),
        }

    for split in args.splits:
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        unique = set()
        calls = capped = 0
        for i, row in enumerate(rows, 1):
            result = job.record(folder, row, lambda r=row: transcribe(job.image_of(r)))
            if result["calls"] != job.record(args.root / "pp6", row)["calls"]:
                raise ValueError("Reader crop counts differ")
            unique.update(result["crops"])
            calls += result["calls"]
            capped += result["truncated"]
            if i % 50 == 0 or i == len(rows):
                print(args.model, split, i, len(unique), calls, capped, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", default="paddle18", choices=["paddle18", "paddle16"])
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--splits", nargs="+", required=True)
    collect(cli.parse_args())
