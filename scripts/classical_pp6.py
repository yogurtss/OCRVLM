"""Compare with a frozen PP6 reading inferred line strips (no word-level retries)."""

from argparse import ArgumentParser
from pathlib import Path

from run_hncd_config import load_config

from ocr_mech.adapters import ctc
from ocr_mech.experiments import classical as job
from ocr_mech.interventions import printed_words


def lines(reader, im):
    texts = [reader.read(panel)[0] for _, _, panel in printed_words.panels(im)]
    return {"pred": "\n".join(texts), "calls": len(texts)}


def collect(cfg, root, splits, device):
    model = ctc.LineCTC(cfg["optional_methods"]["evidence_lines"]["root"], device)
    folder = root / "pp6"
    job.settings(
        folder,
        {
            "revision": ctc.REVISION,
            "device": device,
            "code": job.files([__file__, ctc.__file__, printed_words.__file__]),
        },
    )
    for split in splits:
        rows = job.roster(root, Path(cfg["bench_root"]), split)
        for i, r in enumerate(rows, 1):
            job.record(folder, r, lambda page=r: lines(model, job.image_of(page)))
            if i % 50 == 0 or i == len(rows):
                print(split, i, len(rows), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--splits", nargs="+", required=True)
    args = cli.parse_args()
    collect(load_config(args.config), args.root, args.splits, args.device)
