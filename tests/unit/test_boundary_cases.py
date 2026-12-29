import json
from types import SimpleNamespace

import pytest

from ocr_mech.report.boundary_cases import METHODS, MODELS, pack, publish, verify


def test_local_case_deduplicates_text_and_keeps_raw_unicode_cost(tmp_path):
    bench, output = tmp_path / "images", tmp_path / "report" / "index.html"
    bench.mkdir()
    (bench / "a #.png").touch()
    row = dict(image="a #.png", gt="张，", sample_id="a")
    mask = SimpleNamespace(top=0.2, bottom=0.75, slope=0.15)
    options = {
        model: {key: dict(pred="张," if key == "original" else "张，", truncated=False)
                for key in METHODS} for model in MODELS
    }
    case = pack(bench, output, row, mask, options)
    assert case["image"] == "../images/a%20%23.png"
    assert case["texts"] == ["张,", "张，"]
    assert case["outputs"]["ovis"][:2] == [(0, 1, 0), (1, 0, 0)]
    table = [
        dict(suite="sample", model=model, method=key, reference="original", n=1,
             exact=int(key != "original"), truncated=0, edits=int(key == "original"),
             wins=int(key != "original"), losses=0)
        for model in MODELS for key in METHODS
    ]
    verify([case], table, "sample")
    table[-1]["wins"] = 0
    with pytest.raises(ValueError, match="scores"):
        verify([case], table, "sample")
    with pytest.raises(ValueError, match="Duplicate"):
        verify([case, case], table, "sample")


def test_restrict_raster_path_to_original_collection(tmp_path):
    bench = tmp_path / "inputs"
    bench.mkdir()
    for filename in ("../outside.png", "unknown.svg"):
        (bench / filename).touch()
        with pytest.raises(ValueError, match="benchmark PNG"):
            pack(bench, tmp_path / "entry.html", {"image": filename}, None, {})


def test_markup_in_reference_or_prediction_is_literal_data(tmp_path):
    template = tmp_path / "template.html"
    dest = tmp_path / "inspect" / "index.html"
    template.write_text("__LOCAL_DATA__")
    data = dict(gt="</script><script>alert(1)</script> & 乙")
    publish(data, template, dest)
    raw = dest.read_text()
    assert "<" not in raw and "&" not in raw
    assert json.loads(raw)["suites"] == data
    assert dest.stat().st_mode & 0o077 == 0
    template.write_text("__LOCAL_DATA____LOCAL_DATA__")
    with pytest.raises(ValueError):
        publish(data, template, dest)
