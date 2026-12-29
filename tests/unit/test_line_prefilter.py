from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ocr_mech.experiments.benchmark import Decoder
from ocr_mech.experiments.matrix import compatible, dependencies
from ocr_mech.interventions import line_prefilter
from ocr_mech.interventions.line_scope import Band


def make_image():
    ink = np.full((100, 800, 3), 255, dtype=np.uint8)
    ink[14:65, 38:785:3] = 0
    ink[88:, 50:698:3] = 0
    return Image.fromarray(ink)


def test_prefilter_isolates_at_source_grid(monkeypatch):
    image = make_image()
    band = Band(0, -1, 0.8, 0, 0.7)
    monkeypatch.setattr(line_prefilter, "center_band", lambda x: (band, ""))
    masked, log = line_prefilter.prepare_line(image)
    assert log["masked_input"] and log["side"] == "below"
    assert masked.size == image.size
    assert masked.crop((0, 0, 800, 80)).tobytes() == image.crop((0, 0, 800, 80)).tobytes()
    assert np.asarray(masked)[80:].min() == 255
    monkeypatch.setattr(line_prefilter, "rule_support", lambda _: (0.6, 0.7))
    kept, log = line_prefilter.prepare_line(image)
    assert kept is image and log["reason"] == "ruled"
    with pytest.raises(ValueError, match="thresholds"):
        line_prefilter.prepare_line(image, min_border_ratio=-1)


def test_exactly_one_decode_including_truncation(tmp_path: Path):
    calls = []
    cfg = dict(engine="line_prefilter", min_border_ratio=0.25, rule_threshold=0.6)
    assert dependencies("line_prefilter", cfg) == []
    for arch in ("ovis", "paddle"):
        assert compatible(arch, cfg)
    decoder = object.__new__(Decoder)
    decoder.cfg = dict(
        methods={"line_prefilter": cfg},
        runtime={"max_new_tokens": {"text": 5, "table": 7}},
    )
    decoder.adapter = SimpleNamespace(
        device="cpu", arch="paddle", prepare=lambda image, row: image.size
    )

    def decode(batch, task, limit, method):
        calls.append((batch, task, limit, method))
        return "原样", 5, dict(triggers=0, token_ids=[1, 2, 3, 4, 5])

    decoder.decode = decode
    path = tmp_path / "two.png"
    make_image().save(path)
    row = dict(sample_id="blank", quadrant="", task="text", source="")
    result = decoder.predict(path, row, "line_prefilter", {})
    assert result["at_limit"] and result["pred"] == "原样"
    assert calls == [((800, 100), "text", 5, "baseline")]
    with pytest.raises(ValueError, match="text-only"):
        decoder.predict(path, dict(row, task="table"), "line_prefilter", {})
