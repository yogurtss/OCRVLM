"""Exercise the public launcher and merge on a CPU-only two-shard fixture."""

import csv
from pathlib import Path
import subprocess
import sys

import yaml

from ocr_mech.data.server import write_rows
from ocr_mech.experiments.matrix import bind_run

ROOT = Path(__file__).resolve().parents[2]


def test_server_matrix_cli(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/server.yaml").read_text())
    output = tmp_path / "out"
    cfg.update(
        bench_root=str(tmp_path),
        output_root=str(output),
        suites={"test": {"manifest": "rows.jsonl"}},
    )
    for name in ("paddle16", "ovis"):
        cfg["models"][name]["path"] = "example/" + name
    config = tmp_path / "matrix.yaml"
    config.write_text(yaml.safe_dump(cfg))
    rows = [
        dict(
            sample_id=str(i),
            image="a.png",
            task=task,
            group_id=str(i),
            source="test",
            gt="a",
            quadrant="Q2_normal_clear",
        )
        for i, task in enumerate(("text", "formula", "text"))
    ]
    (tmp_path / "a.png").touch()
    write_rows(tmp_path / "rows.jsonl", rows)
    args = [
        sys.executable,
        "scripts/run_matrix.py",
        "--config",
        str(config),
        "--gpus",
        "0,1",
        "--suites",
        "test",
        "--models",
        "paddle16,ovis",
        "--methods",
        "mv_hlc",
        "--limit-per-task",
        "1",
    ]
    subprocess.run(args + ["--dry-run"], cwd=ROOT, check=True)
    assert not output.exists()
    subprocess.run(args + ["--prepare-only"], cwd=ROOT, check=True)
    for name in ("paddle16", "ovis"):
        folder = output / "test" / "per_task_1" / name
        bind_run(
            folder,
            cfg,
            name,
            ["baseline", "mv_hlc"],
            folder.parent / "manifest.jsonl",
            2,
            False,
        )
        for method in ("baseline", "mv_hlc"):
            for rank in range(2):
                write_rows(
                    folder / f"{method}.shard{rank}of2.jsonl",
                    [dict(sample_id=str(rank), pred="a", latency_s=1, at_limit=False)],
                )
    subprocess.run(args + ["--merge-only"], cwd=ROOT, check=True)
    with (output / "summary.csv").open() as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 4
    assert all(r["n"] == "2" and float(r["formula_cer"]) == 0 for r in results)
