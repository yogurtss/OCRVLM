#!/usr/bin/env python3
"""Pack selected benchmark manifests and only their referenced images for offline use."""

import argparse
from pathlib import Path
import sys
import tarfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_hncd_config import load_config
from ocr_mech.data.server import read_rows, validate_manifest
from ocr_mech.experiments.matrix import choose

ROOT = Path(__file__).resolve().parents[1]


def collect_files(cfg, suites):
    root = (ROOT / cfg["bench_root"]).resolve()
    files = set()
    allowed = (
        root,
        ROOT / "runs/cross_task_pilot/images",
        ROOT / "runs/mitigation_eval/blurred_normals",
    )
    for key in choose(suites, cfg["suites"]):
        spec = cfg["suites"][key]
        manifest = root / spec["manifest"]
        excludes = [root / item for item in spec.get("exclude", [])]
        validate_manifest(manifest, root, excludes)
        for file in [manifest, *excludes]:
            if not file.resolve().is_relative_to(root) or file.suffix != ".jsonl":
                raise ValueError(f"Unexpected manifest {file}")
            files.add(file)
            for row in read_rows(file):
                image = root / row["image"]
                if not any(image.resolve().is_relative_to(folder) for folder in allowed):
                    raise ValueError(f"Unexpected image path {image}")
                if (
                    image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp")
                    or not image.is_file()
                ):
                    raise ValueError(f"Missing or invalid image {image}")
                files.add(image.resolve())
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", default="mini,full")
    parser.add_argument("--out", type=Path, default=Path("runs/ocr-bench.tar"))
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/server.yaml")
    root = (ROOT / cfg["bench_root"]).resolve()
    files = collect_files(cfg, args.suites)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "x", dereference=True) as archive:
        for file in files:
            arcname = (
                Path("data/benchmarks") / file.relative_to(root)
                if file.is_relative_to(root)
                else file.relative_to(ROOT)
            )
            archive.add(file, arcname=arcname, recursive=False)
    print(f"Wrote {len(files)} files to {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
