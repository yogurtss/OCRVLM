"""CPU and CUDA scores for punctuation must never be silently concatenated or substituted."""

from pathlib import Path

import pytest

from ocr_mech.config import save


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import review_line_fields

    monkeypatch.delenv("OCR_FIELD_BACKEND", raising=False)
    monkeypatch.setattr(review_line_fields, "input_hashes", lambda *args: {"test": True})
    return review_line_fields


def populate(module, folder, device):
    path = module.field_path(folder, "method", device)
    payload = dict(inputs=dict(test=True), rows=[dict(sample_id="a", pred=device)])
    if device == "cuda":
        payload["device"] = "cuda:0"
    save(path, payload)
    return path


def test_device_reads_preserve_cpu_inputs_and_select_gpu(driver, tmp_path, monkeypatch):
    cpu = populate(driver, tmp_path, "cpu")
    before = cpu.read_bytes()
    assert driver.load_reviews([tmp_path], "method", {})[0]["a"]["pred"] == "cpu"
    gpu = populate(driver, tmp_path, "cuda")
    inputs = {}
    assert driver.load_reviews([tmp_path], "method", inputs)[0]["a"]["pred"] == "cuda"
    assert list(inputs) == [str(gpu)] and cpu.read_bytes() == before
    monkeypatch.setenv("OCR_FIELD_BACKEND", "cpu")
    assert driver.load_reviews([tmp_path], "method", {})[0]["a"]["pred"] == "cpu"


def test_incomplete_cuda_review_fails_before_mixing(driver, tmp_path, monkeypatch):
    a, b = tmp_path / "first", tmp_path / "second"
    populate(driver, a, "cpu")
    populate(driver, b, "cpu")
    populate(driver, a, "cuda")
    with pytest.raises(ValueError, match="Incomplete CUDA"):
        driver.load_reviews([a, b], "method", {})
    monkeypatch.setenv("OCR_FIELD_BACKEND", "cuda")
    with pytest.raises(ValueError, match="Missing requested"):
        driver.load_reviews([b], "method", {})
    with pytest.raises(ValueError, match="Unknown"):
        driver.field_path(a, "method", "unrecognized")


def test_disagreeing_device_is_not_silently_replaced(driver, tmp_path):
    cpu = populate(driver, tmp_path, "cpu")
    gpu = populate(driver, tmp_path, "cuda")
    gpu.write_bytes(cpu.read_bytes())
    with pytest.raises(ValueError, match="device"):
        driver.load_reviews([tmp_path], "method", {})

def test_crossing_boundary_can_change_only_format(driver):
    from score_field_devices import summarize

    rows = [dict(sample_id="first", gt="词，语"), dict(sample_id="second", gt="好")]
    cpu = dict(first=dict(pred="词,语", width_gain=6.92), second=dict(pred="好"))
    gpu = dict(first=dict(pred="词，语", width_gain=6.94), second=dict(pred="好"))
    result = summarize(rows, cpu, gpu, 6.93)
    assert result["changed_body"] == result["cuda_edits"] == 0
    assert result["same_nfkc"] == result["cpu_edits"] == result["crossed"] == 1
    assert result["flip_cpu"] == 6.92 and result["flip_cuda"] == 6.94
    with pytest.raises(ValueError, match="complete"):
        summarize(rows[:1], cpu, gpu, 6.93)
