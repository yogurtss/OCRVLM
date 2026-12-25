from pathlib import Path

import pytest
import yaml

from ocr_mech.data.server import read_rows, validate_manifest, write_rows
from ocr_mech.experiments.matrix import bind_run, checkpoint, merge, part, plan


@pytest.fixture
def cfg():
    return yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())


def test_matrix_filters_dependencies_and_presets(cfg):
    matrix = plan(cfg, "paddle18,ovis", "expanded_cec,ds_dcd_plus")
    assert matrix["paddle18"] == ["baseline", "hncd_v2_full", "expanded_cec", "ds_dcd_plus"]
    assert matrix["ovis"] == ["baseline", "hncd_v2_full"]
    assert plan(cfg, "ovis", preset="dual")["ovis"] == ["baseline", "hncd_v2_full", "mv_hlc"]
    with pytest.raises(ValueError, match="compatible"):
        plan(cfg, "ovis", "ds_dcd_plus")
    for name in cfg["presets"]:
        assert plan(cfg, preset=name)["paddle16"][0] == "baseline"
    assert set(plan(cfg, preset="all")["paddle16"]) == set(cfg["methods"])
    assert "raw" not in plan(cfg, models="ovis", preset="all")["ovis"]
    for model, method in (("ovis", "cec"), ("paddle16", "typo"), ("unknown", "baseline")):
        with pytest.raises(ValueError):
            plan(cfg, model, method)


def test_matrix_rejects_changed_runs(tmp_path, cfg):
    manifest = tmp_path / "test.jsonl"
    write_rows(manifest, [{"sample_id": "x"}])
    folder = tmp_path / "out"
    args = folder, cfg, "paddle16", ["baseline"], manifest
    bind_run(*args, 2, False)
    bind_run(*args, 2, True)
    with pytest.raises(ValueError, match="settings changed"):
        bind_run(*args, 3, False)
    cfg["methods"]["baseline"]["alpha"] = 1
    with pytest.raises(ValueError, match="Method"):
        bind_run(*args, 2, False)


def test_shards_require_exact_coverage_and_preserve_order(tmp_path):
    rows = [{"sample_id": str(i), "pred": "x"} for i in range(5)]
    a, b = [part(tmp_path, "baseline", i, 2) for i in range(2)]
    write_rows(a, reversed(rows[::2]))
    with pytest.raises(FileNotFoundError):
        merge(tmp_path, "baseline", rows, 2)
    write_rows(b, rows[1:2])
    with pytest.raises(ValueError, match="missing"):
        merge(tmp_path, "baseline", rows, 2)
    write_rows(b, [rows[1], rows[1]])
    with pytest.raises(ValueError, match="Duplicate"):
        merge(tmp_path, "baseline", rows, 2)
    write_rows(b, rows[1::2])
    with b.open("ab") as out:
        out.write(b'{"sample_id":"unfinished')
    assert len(checkpoint(b, rows[1::2])) == 2
    assert read_rows(merge(tmp_path, "baseline", rows, 2)) == rows


@pytest.mark.parametrize("field", ["image", "group_id"])
def test_manifest_isolation(tmp_path, field):
    image = tmp_path / "a.png"
    image.touch()
    row = dict(
        sample_id="a",
        task="text",
        quadrant="Q2_normal_clear",
        group_id="a",
        image=image.name,
        gt="A",
        source="s",
    )
    manifest, train = tmp_path / "eval.jsonl", tmp_path / "train.jsonl"
    write_rows(manifest, [row])
    with pytest.raises(FileNotFoundError):
        validate_manifest(manifest, tmp_path, [train])
    other = dict(row, sample_id="b", image="b.png", group_id="b")
    other[field] = row[field]
    write_rows(train, [other])
    with pytest.raises(ValueError, match="overlap"):
        validate_manifest(manifest, tmp_path, [train])
