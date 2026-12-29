"""Generate OCR predictions from original and deterministic pixel-only views."""

from argparse import ArgumentParser
from pathlib import Path

from run_hncd_config import load_config

from ocr_mech.experiments.classical import collect
from ocr_mech.interventions.ink_views import VIEWS

if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--model", default="paddle18", choices=["paddle18", "paddle16", "ovis"])
    cli.add_argument("--splits", nargs="+", default=["lock", "dev"])
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    cli.add_argument("--subset", choices=["all", "chaos", "other"], default="all")
    args = cli.parse_args()
    collect(
        load_config(args.config),
        args.root,
        args.splits,
        args.model,
        args.device,
        args.views,
        subset=args.subset,
    )
