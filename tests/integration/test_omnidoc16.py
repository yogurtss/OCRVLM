"""Exercise the native annotation path with tiny local pages and no network or GPU."""

import json
from pathlib import Path
import sys

from PIL import Image
import pytest
import yaml

from ocr_mech.config import digest, read
from ocr_mech.data import omnidoc16
from ocr_mech.data.server import read_rows, sample_groups, validate_rows, write_rows


def page(name):
    box = [1.2, 1, 15.1, 1, 15.1, 18, 1.2, 18]
    return dict(
        page_info=dict(
            image_path=name,
            width=32,
            height=20,
            page_attribute=dict(language="simplified_chinese", subset="v1.5", data_source="book"),
        ),
        layout_dets=[
            dict(category_type="text_block", text="测试", poly=box),
            dict(category_type="equation_isolated", latex="x^2", poly=box),
            dict(category_type="table", html="<table></table>", poly=box),
            dict(category_type="text_block", ignore=True, text="omit", poly=box),
            dict(category_type="figure"),
        ],
    )


def test_omni16_document_sampling_and_training_isolation(tmp_path):
    pages = [page("a.pdf_1.png"), page("a.pdf_2.png"), page("b.pdf_1.png")]
    rows = omnidoc16.regions(pages, 4, tmp_path)
    assert len(rows) == 9
    assert rows[0]["group_id"] == rows[3]["group_id"] != rows[6]["group_id"]
    half = sample_groups(rows, 20, 0.5)
    assert len(half) in (3, 6)
    assert len({r["group_id"] for r in half}) == 1
    training = tmp_path / "train.jsonl"
    write_rows(training, [dict(sample_id="train", group_id="omnidoc_a.pdf_4", image="other.jpg")])
    with pytest.raises(ValueError, match="overlap"):
        validate_rows(rows, "omni", tmp_path, [training], False, omnidoc16.document_id)


def test_omni16_cli_and_cache(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.chdir(root)
    import run_matrix

    mount = tmp_path / "raw"
    (mount / "images").mkdir(parents=True)
    manifest = mount / "OmniDocBench.json"
    manifest.write_text(json.dumps([page("one.png"), page("two.png")]))
    monkeypatch.setattr(omnidoc16, "ANNOTATION_SHA256", digest(manifest))
    monkeypatch.setenv("OCR_OMNIDOC16_ROOT", str(mount))
    monkeypatch.setenv("OCR_MODEL_PADDLE16", "test/model")
    dest = tmp_path / "run"
    args = [
        "run_matrix.py",
        "--suites",
        "omnidoc16",
        "--models",
        "paddle16",
        "--methods",
        "baseline",
        "--output-root",
        str(dest),
        "--ratio",
        "0.5",
        "--gpus",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--dry-run"])
    run_matrix.main()
    assert not dest.exists()

    downloaded = []

    def fetch(path, relative):
        downloaded.append(relative)
        Image.new("RGB", (32, 20)).save(path)

    monkeypatch.setattr(omnidoc16, "obtain", fetch)
    monkeypatch.setattr(sys, "argv", args + ["--prepare-only", "--download-omnidoc16"])
    run_matrix.main()
    assert len(downloaded) == 1
    record = read(next((dest / "experiments").glob("*/experiment.json")))
    dataset = record["datasets"]["omnidoc16"]
    assert dataset["revision"] == omnidoc16.REVISION
    assert dataset["pages"] == 1 and dataset["before"]["groups"] == 2
    rows = read_rows(Path(dataset["output"]) / "manifest.jsonl")
    assert [r["task"] for r in rows] == ["text", "formula", "table"]
    assert rows[0]["lang"] == "zh" and rows[0]["meta"]["bbox"] == [0, 0, 20, 20]
    with Image.open(rows[0]["image"]) as crop:
        assert crop.size == (20, 20)
    cfg = Path(record["config_path"])
    assert yaml.safe_load(cfg.read_text())["suites"]["omnidoc16"]["ratio"] == 0.5
    monkeypatch.setattr(sys, "argv", ["run_matrix.py", "--config", str(cfg), "--prepare-only"])
    run_matrix.main()
    assert len(downloaded) == 1
    Image.new("RGB", (32, 20), "red").save(mount / downloaded[0])
    with pytest.raises(ValueError, match="page changed"):
        run_matrix.main()
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="v1.6"):
        run_matrix.main()
