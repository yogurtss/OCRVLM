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


def test_group_sample_is_nested_stable_and_preserves_pairs():
    from ocr_mech.data.server import sample_groups

    rows = [dict(group_id=f"doc{i}", source=src) for i in range(10) for src in ["clear", "real"]]
    small = sample_groups(rows, 99, 0.2)
    large = sample_groups(rows, 99, 0.6)
    assert len(small) == 4 and len(large) == 12
    assert all(r in large for r in small)
    assert small == list(reversed(sample_groups(rows[::-1], 99, 0.2)))
    assert len({r["group_id"] for r in small}) == 2
    assert small != sample_groups(rows, 100, 0.2)
    assert len(sample_groups(rows, 99, 1, {"real": 0.3})) == 6
    with pytest.raises(ValueError, match="Conflicting"):
        sample_groups(rows, 99, 1, {"clear": 1, "real": 0.1})
    with pytest.raises(ValueError, match="Unknown"):
        sample_groups(rows, 99, 1, {"typo": 0.3})
    for value in (0, -1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="ratio"):
            sample_groups(rows, 99, value)


def test_record_failed_attempt(tmp_path):
    from ocr_mech.config import read
    from ocr_mech.experiments.records import record_run

    with pytest.raises(RuntimeError, match="failure"):
        with record_run(tmp_path, "prepare", "trial") as (record, folder):
            raise RuntimeError("failure")
    item = read(folder / "experiment.json")
    assert item["status"] == "failed" and item["tag"] == "trial"
    assert "failure" in (folder / "report.md").read_text()
    assert read(tmp_path / "experiments.jsonl")["id"] == item["id"]


def test_exact_ratio_rounding():
    from ocr_mech.data.server import sample_groups

    rows = [dict(group_id=i, source="test") for i in range(100)]
    assert len(sample_groups(rows, 99, 0.07)) == 7


def test_shared_adapter_method_list_has_stable_yaml(tmp_path):
    from ocr_mech.experiments.records import snapshot_config

    methods = ["baseline", "hncd_v2_full"]
    cfg = dict(methods={"z": {}, "a": {}}, matrix={"paddle": methods, "adapter": methods})
    first, second = {}, {}
    snapshot_config(first, tmp_path, cfg, [])
    restored = yaml.safe_load((tmp_path / "resolved.yaml").read_text())
    assert list(restored["methods"]) == ["z", "a"]
    snapshot_config(second, tmp_path, restored, [])
    assert first["config_sha256"] == second["config_sha256"]


def test_bvce_plan_and_locked_settings(cfg, tmp_path):
    from dataclasses import asdict
    from ocr_mech.interventions.bvce import BVCEConfig

    cfg["models"]["oxr"]["path"] = str(tmp_path)
    names = "paddle16,paddle18,ovis,oxr"
    matrix = plan(cfg, names, preset="bvce")
    assert matrix["paddle16"] == matrix["paddle18"] == ["baseline", "bvce_lam0", "bvce", "bvce_c3e"]
    assert matrix["ovis"] == matrix["oxr"] == ["baseline"]
    with pytest.raises(ValueError, match="compatible"):
        plan(cfg, "ovis,oxr", "bvce_c3e")
    assert "bvce_c3e" in plan(cfg, "paddle16", preset="core")["paddle16"]
    for method, mode, weight in (
        ("bvce_c3e", "c3e", 0.5),
        ("bvce", "global", 0.5),
        ("bvce_lam0", "global", 0.0),
    ):
        expected = BVCEConfig(verify_mode=mode, pmi_lambda=weight)
        assert cfg["methods"][method] == dict(engine="bvce", **asdict(expected))
    cfg["methods"]["bvce_c3e"]["verify_mode"] = "typo"
    with pytest.raises(ValueError, match="verification mode"):
        plan(cfg, "paddle16", "bvce_c3e")


@pytest.mark.parametrize("task", ["table", "text", "formula"])
def test_bvce_decoder_uses_yaml_and_preserves_statistics(cfg, task, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from ocr_mech.experiments import benchmark

    decoder = object.__new__(benchmark.Decoder)
    decoder.cfg = cfg
    cfg["methods"]["bvce_c3e"]["accept_margin"] = 1.25
    decoder.adapter = SimpleNamespace(model=object(), tok=object(), merge=2, processor=Mock())
    decoder.adapter.processor.decode.return_value = "pred"
    decoder.mask, decoder.tables, decoder.struct, decoder.eos = object(), object(), object(), {4}
    stats = {"selected": "dsha", "n_candidates": 2} if task == "table" else {"dsha_flips": 1}
    generate = Mock(return_value=([1, 2], stats))
    monkeypatch.setattr(benchmark, "generate_bvce", generate)
    assert decoder.decode({}, task, 17, "bvce_c3e") == ("pred", 2, stats)
    args, kwargs = generate.call_args
    assert args[4].accept_margin == 1.25
    assert kwargs["max_new_tokens"] == 17 and kwargs["task"] == task
    assert kwargs["struct_vocab"] is (decoder.struct if task == "table" else None)
