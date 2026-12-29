from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from ocr_mech.data.form_margins import CONDITIONS, fields, paired_images
from ocr_mech.metrics.form_margins import evaluate, markers, pair_rows


def entity():
    return {
        "box": [10, 32, 210, 44],
        "text": "hello OCR line",
        "words": [
            dict(text="hello", box=[12, 32, 60, 44]),
            dict(text="OCR", box=[74, 32, 108, 44]),
            dict(text="line", box=[120, 32, 200, 44]),
        ],
    }


def test_coverage_and_pixels():
    other = entity()
    other["words"] = [dict(text="neighbor", box=[30, 20, 70, 30])]
    (row,) = fields([entity(), other], (240, 80))
    assert row["fraction"] == 0.8 and row["stratum"] == "neighbor"
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (80, 240, 3), dtype=np.uint8))
    samples = paired_images(image, row)
    assert set(samples) == set(CONDITIONS)
    for k in ("blank", "top_only", "bottom_only", "wide", "fixed"):
        assert np.array_equal(np.asarray(samples[k])[8:-8], np.asarray(samples["tight"]))
    for key, side in (("top_only", slice(None, 8)), ("bottom_only", slice(-8, None))):
        assert np.array_equal(np.asarray(samples[key])[side], np.asarray(samples["wide"])[side])
        assert not np.array_equal(
            np.asarray(samples[key])[side], np.asarray(samples["blank"])[side]
        )
    other["words"][0]["box"][3] = 40
    assert not list(fields([entity(), other], (240, 80)))


def test_reject_multiple_lines_and_clipped_fields():
    row = entity()
    assert next(fields([row], (215, 80)))["stratum"] == "clear"
    assert not list(fields([row], (210, 80)))
    row["words"][0]["box"] = [12, 32, 40, 34]
    assert not list(fields([row], (240, 80)))


def example():
    return dict(
        sample_id="x",
        tier="wide",
        gt="Hello  test",
        stratum="neighbor",
        group_id="1",
        meta=dict(
            field="a",
            support=dict(
                top=[
                    dict(text="HELLO", coverage=1),
                    dict(text="same", coverage=0.7),
                    dict(text="READ", coverage=0.6),
                ],
                bottom=[dict(text="same", coverage=0.9), dict(text="EMIT", coverage=0.4)],
            ),
        ),
    )


def test_overlap_and_scores():
    row = example()
    assert markers(row) == dict(top={"read"}, bottom=set())
    base = {"x": {"pred": "read Hello test"}}
    blank = {"x": {"pred": "Hello test"}}
    rows = list(evaluate([row], dict(baseline=base, blank=blank)))
    assert rows[0]["top_matched"] == 1 and rows[1]["top_matched"] == 0
    assert rows[1]["delta"] == -0.5 == rows[1]["ci_high"]
    assert rows[0]["wer"] == 0.5 and rows[1]["rescued"] == 1


def test_reject_changed_target_or_missing_controls():
    row = example()
    controls = [dict(deepcopy(row), sample_id=k, tier=k) for k in CONDITIONS[1:]]
    outputs = {c["sample_id"]: dict(pred="read") for c in controls}
    assert pair_rows([row], controls, outputs)["tight"]["x"]["pred"] == "read"
    with pytest.raises(ValueError, match="Missing paired"):
        pair_rows([row], controls[1:], outputs)
    controls[0]["meta"]["support"]["top"] = []
    with pytest.raises(ValueError, match="Different field"):
        pair_rows([row], controls, outputs)
