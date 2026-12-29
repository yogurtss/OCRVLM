#!/usr/bin/env python3
"""Validate controlled renderings with local fonts. Save checksums only."""

import argparse
from pathlib import Path

from ocr_mech.config import save, read
from ocr_mech.data.future_context import LOCK, fonts, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--english", default="DejaVuSerif.ttf")
    p.add_argument("--chinese", default="simsun.ttc")
    p.add_argument("--create", type=Path)
    args = p.parse_args()
    records = manifest(fonts(args.english, args.chinese))
    if args.create:
        if args.create.exists():
            raise FileExistsError(args.create)
        save(args.create, records)
    elif read(LOCK) != records:
        raise ValueError("One or more localized pairs differ from the frozen renderings")
    print(
        len(records["pairs"]),
        "pairs",
        len(records["contexts"]) * len(records["states"]),
        "images per pair",
    )


if __name__ == "__main__":
    main()
