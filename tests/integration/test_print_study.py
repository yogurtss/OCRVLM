import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.config import load, read, save
from ocr_mech.data.render import local_font
from ocr_mech.experiments import print_study

ROOT = Path(__file__).resolve().parents[2]


def test_sharded_print_resume_and_report(tmp_path, monkeypatch):
    cfg = load(ROOT / "configs/print_pilot.yaml")
    cfg["output_root"] = str(tmp_path)
    cfg["dataset"]["items"] = cfg["dataset"]["items"][:2]
    cfg["print"].update(sizes=[12], size_contrast=None, positions_per_poem=1, bootstrap=20)
    try:
        local_font(dict(language="zh", font=None, font_size=12))
    except FileNotFoundError:
        pytest.skip("Requires a local CJK font")
    run = print_study.run
    with pytest.raises(FileNotFoundError):
        run(cfg, "run", 0, 2)
    run(cfg, "prepare")
    rows = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    outputs, pixels = {}, {}
    for row in rows:
        original = cfg["dataset"]["items"][row["poem"]][1]
        with Image.open(tmp_path / row["image"]) as image:
            outputs[image.tobytes()] = original if row["context"] == "original" else row["gt"]
            pixels[row["poem"], row["context"], row["condition"]] = image.copy()
        if row["context"] == "shuffled":
            other = pixels[row["poem"], "original", row["condition"]]
            assert (
                pixels[row["poem"], row["context"], row["condition"]].crop(row["bbox"]).tobytes()
                == other.crop(row["bbox"]).tobytes()
            )

    fake = SimpleNamespace(
        revision="test",
        device="cpu",
        info=lambda: dict(frozen=True),
        prepare=lambda image, box: SimpleNamespace(
            mapping=SimpleNamespace(grid=[1, 1]), key=image.tobytes()
        ),
        generate=lambda inp: outputs.pop(inp.key),
    )
    monkeypatch.setattr(print_study, "adapter", lambda config: fake)
    run(cfg, "run", 0, 2)
    with pytest.raises(ValueError, match="4 missing"):
        run(cfg, "report")
    run(cfg, "run", 1, 2)
    assert not outputs
    run(cfg, "run")
    assert read(tmp_path / "workers/1_0.json")["resumed"] == 8
    results = read(tmp_path / "results.json")
    assert results["paired_original_minus_shuffled"][0]["mean"] == 1
    assert [g["matched_srr"] for g in results["groups"]] == [1, 0]
    extra = tmp_path / "predictions/extra.json"
    save(extra, {})
    with pytest.raises(ValueError, match="1 extra"):
        run(cfg, "report")
    extra.unlink()
    fake.revision = "other"
    with pytest.raises(ValueError, match="mismatched"):
        run(cfg, "run")
    cfg["seed"] += 1
    with pytest.raises(ValueError, match="configuration"):
        run(cfg, "report")
