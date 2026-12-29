"""Render the repeated and nonrepeated letter control pages."""

from argparse import ArgumentParser
from pathlib import Path

from ocr_mech.data.classical_insert import build

if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("configs/datasets/classical_insert.tsv"))
    cli.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    cli.add_argument("--output", type=Path, default=Path("runs/classical/pages"))
    args = cli.parse_args()
    build(args.input, args.fonts, args.output)
