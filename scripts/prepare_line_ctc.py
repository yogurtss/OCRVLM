"""Fetch only the three immutable files for the optional CTC control."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ocr_mech.adapters.ctc import FILES, REPO, REVISION
from ocr_mech.config import digest


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("OCR_MODEL_PP6", "runs/line_ctc"))
    args = parser.parse_args()
    for name, expected in FILES.items():
        path = args.root / name
        if not path.exists():
            hf_hub_download(REPO, name, revision=REVISION, local_dir=args.root)
        if digest(path) != expected:
            raise ValueError(f"Unexpected checksum in {path}")
        print(name, expected)


if __name__ == "__main__":
    main()
