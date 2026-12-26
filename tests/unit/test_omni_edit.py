import pytest

from ocr_mech.data.server import read_rows, write_rows
from ocr_mech.experiments.matrix import part, worker
from ocr_mech.metrics.matrix import breakdown
from ocr_mech.metrics.omni_edit import edit_counts, page_id


def test_page_weighting_and_insertions():
    rows, preds, details = [], {}, {}
    for sid, page, gt, pred in (
        ("1", "a", "a", "axxx"),
        ("2", "a", "bbbbbb", "bbbbbb"),
        ("3", "b", "c", "c"),
    ):
        rows.append(
            dict(
                sample_id=sid,
                source="omnidoc16_book",
                task="text",
                group_id="same_document",
                quadrant="Q2_normal_clear",
                meta={"parent_page": page},
                gt=gt,
            )
        )
        preds[sid] = dict(pred=pred, latency_s=1, at_limit=False)
        details[sid] = dict(cer=3 if sid == "1" else 0, base_latency=1)
    datasets, tasks, _ = breakdown(rows, preds, details, "paddle")
    scores = datasets["OmniDocBench 1.6"]
    assert scores["text_edit_pages"] == 2
    assert scores["text_edit"] == tasks[0]["text_edit"] == pytest.approx((3 / 10 + 0) / 2)
    assert scores["ocr_cer"] == 1
    assert scores["formula_edit"] is None
    assert page_id(dict(sample_id="p", meta={"page_index": 0})) == ("page_index", 0)


def test_edit_normalization():
    assert edit_counts("text", r"① 中文、A! $\alpha$", "1中文Aα")[0] == 0
    assert edit_counts("text", "A", "a") == (1, 1)
    assert edit_counts("text", "xyz", "") == (3, 3)
    assert edit_counts("formula", r"\[X^{2}\tag{\text{2}}\]", "x^2") == (0, 3)
    assert edit_counts("formula", "x", "xy") == (1, 2)


def test_shard_progress_with_partial_cache(tmp_path, monkeypatch, capsys):
    from ocr_mech.experiments import benchmark

    class Decoder:
        def __init__(self, *args):
            pass

        def predict(self, image, row, method, deps):
            assert row["sample_id"] == "1"
            return dict(sample_id="1", pred="new")

    monkeypatch.setattr(benchmark, "Decoder", Decoder)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("OCR_PROGRESS", raising=False)
    cfg = dict(
        runtime={"resume": True},
        seed=0,
        methods={"baseline": {}},
        models={"tiny": {}},
        bench_root=str(tmp_path),
        output_root=str(tmp_path),
        provenance=dict(experiment_id="new", config_sha256="digest"),
    )
    folder = tmp_path / "small"
    manifest = folder / "manifest.jsonl"
    rows = [dict(sample_id=str(i), source=str(i), image="a.png") for i in range(4)]
    write_rows(manifest, rows)
    cache = part(folder / "tiny", "baseline", 1, 2)
    write_rows(cache, [dict(sample_id="3", pred="old")])
    args = (cfg, {"tiny": ["baseline"]}, [(folder, manifest)], 1, 2, "3")
    worker(*args)
    output = capsys.readouterr().err
    assert "GPU 3 [2/2] small tiny/baseline" in output
    assert "1/2" in output and "2/2 [" in output and "\r" not in output
    assert [p["pred"] for p in read_rows(cache)] == ["old", "new"]
    monkeypatch.setenv("OCR_PROGRESS", "0")
    write_rows(cache, [dict(sample_id="3", pred="old")])
    worker(*args)
    assert not capsys.readouterr().err
    worker(*args)
    assert "cached 2/2" in capsys.readouterr().out
