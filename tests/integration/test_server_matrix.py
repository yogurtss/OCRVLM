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

    # Each score is traceable even after another invocation replaces the latest summary.
    import json
    from ocr_mech.config import digest

    history = list(map(json.loads, (output / "experiments.jsonl").read_text().splitlines()))
    assert [h["stage"] for h in history] == ["prepare", "merge"]
    dest = output / "experiments" / results[0]["experiment_id"]
    assert (dest / "summary.csv").read_bytes() == (output / "summary.csv").read_bytes()
    assert (dest / "input_0_matrix.yaml").read_bytes() == config.read_bytes()
    resolved = dest / "resolved.yaml"
    assert results[0]["config_sha256"] == digest(resolved)
    assert Path(results[0]["config_path"]) == resolved
    assert yaml.safe_load(resolved.read_text())["execution"]["methods"] == "mv_hlc"
    subprocess.run(
        [
            sys.executable,
            "scripts/run_matrix.py",
            "--config",
            str(resolved),
            "--gpus",
            "0,1",
            "--merge-only",
        ],
        cwd=ROOT,
        check=True,
    )
    new_item = json.loads((output / "experiments.jsonl").read_text().splitlines()[-1])
    assert new_item["id"] != results[0]["experiment_id"]
    assert new_item["config_sha256"] == results[0]["config_sha256"]


def test_yaml_mount_and_source_ratio(tmp_path, monkeypatch):
    import json
    from ocr_mech.data.server import read_rows

    root = tmp_path / "private"
    (root / "images").mkdir(parents=True)
    rows = []
    for n in range(8):
        filename = f"{n}.png"
        (root / "images" / filename).touch()
        rows.append(
            dict(
                sample_id=str(n),
                image=filename,
                group_id=f"g{n // 2}",
                task="text",
                source="a" if n < 4 else "b",
                gt="x",
                quadrant="Q2_normal_clear",
            )
        )
    write_rows(root / "splits" / "eval.jsonl", rows)
    overlay = tmp_path / "data.yaml"
    overlay.write_text("""# Preserve this comment
bench_root: ${MY_TEST_ROOT}
suites:
  mine:
    root: private
    image_root: images
    manifest: splits/eval.jsonl
    source_ratios: {b: 0}
    ratio: 0.5
""")
    monkeypatch.setenv("MY_TEST_ROOT", str(tmp_path))
    out = tmp_path / "results"
    args = [
        sys.executable,
        "scripts/run_matrix.py",
        "--dataset-config",
        str(overlay),
        "--suites",
        "mine",
        "--models",
        "paddle16",
        "--seed",
        "42",
        "--output-root",
        str(out),
    ]
    subprocess.run(args + ["--prepare-only"], cwd=ROOT, check=True)
    subprocess.run(args + ["--prepare-only", "--ratio", "1"], cwd=ROOT, check=True)
    records = list(map(json.loads, (out / "experiments.jsonl").read_text().splitlines()))
    for summary, size in zip(records, (2, 4), strict=True):
        path = out / summary["record"]
        info = json.loads(path.read_text())
        data = info["datasets"]["mine"]
        assert data["seed"] == 42
        assert data["selected"]["sources"] == {"a": size}
        chosen = read_rows(Path(data["output"]) / "manifest.jsonl")
        assert all(Path(row["image"]).exists() for row in chosen)
        assert (path.parent / "input_1_data.yaml").read_bytes() == overlay.read_bytes()
        assert yaml.safe_load((path.parent / "resolved.yaml").read_text())["bench_root"] == str(
            tmp_path
        )
