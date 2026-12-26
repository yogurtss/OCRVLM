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


def test_dataset_reports_separate_tasks_and_rebuild_without_models(tmp_path):
    import json

    output = tmp_path / "run"
    cfg = yaml.safe_load((ROOT / "configs/server.yaml").read_text())
    cfg.update(
        bench_root=str(tmp_path),
        output_root=str(output),
        suites={"mixed": {"manifest": "mixed.jsonl"}},
    )
    cfg["models"]["paddle16"]["path"] = "example/model"
    config = tmp_path / "matrix.yaml"
    config.write_text(yaml.safe_dump(cfg))
    html = "<table><tr><td>A</td></tr></table>"
    examples = [
        ("omnidocbench_block", "text", "abc", "abc"),
        ("omnidocbench_block", "text", "ab", "ax"),
        ("omnidocbench_block", "formula", "x^{2}", "x^2"),
        ("omnidocbench_block", "table", html, html),
        ("real5_omnidocbench_block", "text", "ab", ""),
        ("real5_omnidocbench_block", "formula", "x", "y"),
        ("chaos_bench_block", "text", "", "typo"),
        ("omnidoc16_v1.5", "formula", "1", "1"),
        ("omnidoc16_equation_hard", "formula", "1", "0"),
        ("omnidoc16_equation_hard", "formula", "2", "0"),
    ]
    rows, predictions = [], []
    for i, (source, task, gt, pred) in enumerate(examples):
        quadrant = "Q3_degraded_normal" if source.startswith("real5") else "Q2_normal_clear"
        row = dict(
            sample_id=str(i),
            source=source,
            task=task,
            gt=gt,
            group_id=str(i),
            image="sample.png",
            quadrant=quadrant,
        )
        if not gt:
            row.update(quadrant="Q1_faithful", spans=[dict(visible="typo", prior="type")])
        rows.append(row)
        predictions.append(
            dict(
                sample_id=str(i),
                task=task,
                pred=pred,
                latency_s=1,
                at_limit=False,
                experiment_id="previous",
            )
        )
    (tmp_path / "sample.png").touch()
    write_rows(tmp_path / "mixed.jsonl", rows)
    args = [
        sys.executable,
        "scripts/run_matrix.py",
        "--config",
        str(config),
        "--models",
        "paddle16",
        "--methods",
        "baseline",
        "--suites",
        "mixed",
        "--gpus",
        "0",
    ]
    subprocess.run(args + ["--prepare-only"], cwd=ROOT, check=True)
    model = output / "mixed/paddle16"
    bind_run(model, cfg, "paddle16", ["baseline"], model.parent / "manifest.jsonl", 1, False)
    write_rows(model / "baseline.shard0of1.jsonl", predictions)
    subprocess.run(args + ["--merge-only"], cwd=ROOT, check=True)

    with (output / "summary.csv").open() as stream:
        values = {r["dataset"]: r for r in csv.DictReader(stream)}
    assert len(values) == 4
    omni = values["OmniDocBench"]
    assert omni["ocr_n"] == "2" and float(omni["ocr_cer"]) == 0.25
    assert float(omni["text_edit"]) == 0.25 and omni["text_edit_pages"] == "2"
    assert float(omni["formula_edit"]) == 0 and omni["formula_edit_pages"] == "1"
    assert float(omni["ocr_exact_rate"]) == 0.5
    assert omni["formula_n"] == "1" and float(omni["formula_cer"]) == 0
    assert float(omni["formula_raw_cer"]) > 0 and float(omni["formula_exact_rate"]) == 1
    assert omni["tables"] == "1" and float(omni["teds"]) == 1
    real = values["Real5-OmniDocBench"]
    assert float(real["ocr_cer"]) == float(real["formula_cer"]) == 1
    assert float(real["text_edit"]) == float(real["formula_edit"]) == 1
    assert not values["CHAOS-Bench"]["text_edit"]
    assert real["teds"] == "" and real["clear_text_cer"] == ""
    assert values["CHAOS-Bench"]["ocr_cer"] == "" and float(values["CHAOS-Bench"]["recall"]) == 1
    assert float(values["OmniDocBench 1.6"]["formula_cer"]) == 2 / 3
    score = json.loads((model / "baseline.score.json").read_text())
    assert score["by_dataset"]["OmniDocBench"]["ocr_exact"] == 1
    assert sum(s["n"] for s in score["by_task"]) == len(rows)
    uid = omni["experiment_id"]
    archive = output / "experiments" / uid
    reports = list((archive / "datasets").glob("*.md"))
    assert len(reports) == 4
    single = next(p for p in reports if p.name.endswith("_OmniDocBench.md")).read_text()
    assert "OCR 正文" in single and "Formula 公式" in single and "Real5" not in single
    assert "Text Edit ↓" in single and "Formula Edit ↓" in single and "CDM" not in single
    with (output / "suite_summary.csv").open() as stream:
        assert [r["n"] for r in csv.DictReader(stream)] == ["10"]

    # Only the archived config, selected manifest and merged predictions are needed.
    (tmp_path / "sample.png").unlink()
    (tmp_path / "mixed.jsonl").unlink()
    (model / "baseline.shard0of1.jsonl").unlink()
    rebuild = [sys.executable, "scripts/report_matrix.py", "--output-root", str(output), "--all"]
    quiet = subprocess.run(rebuild + ["--no-progress"], cwd=ROOT, check=True, capture_output=True)
    assert b"sample/s" not in quiet.stderr
    assert (output / "reports/index.md").exists()
    for name in ("summary.csv", "summary.md", "by_task.csv", "suite_summary.csv"):
        assert (output / "reports" / uid / name).read_bytes() == (archive / name).read_bytes()
    predictions[0]["experiment_id"] = "other"
    write_rows(model / "baseline.jsonl", predictions)
    assert subprocess.run(rebuild, cwd=ROOT).returncode != 0
