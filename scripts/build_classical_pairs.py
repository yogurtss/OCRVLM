"""Make two disjoint sets of new printed pages locally."""

from argparse import ArgumentParser
from pathlib import Path

from ocr_mech.data.classical_pairs import build

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("configs/datasets/classical_pairs.tsv"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("runs/classical/pages"))
    args = parser.parse_args()
    build(args.input, args.fonts, args.output)
