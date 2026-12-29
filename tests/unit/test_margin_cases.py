import json
from pathlib import Path

import pytest
from PIL import Image

from ocr_mech.report.margin_cases import phrases, render, store_image


def test_unique_witnesses_match_metadata_and_keep_raw_output():
    refs = dict(target="１２AB", own="别的一段文字", alien="别的新文字段")
    excluded = ["新的文字", "新文字段"]
    checks = dict(example=dict(target=1, own=1, alien=0, edits=8))
    output = "12 AB!别的一段\n新文字段"
    observed = {"example": dict(pred=output, truncated=False)}
    reported = phrases(observed, refs, excluded, checks)["example"]
    assert reported["text"] == output
    assert reported["hits"] == {"target": "12AB", "own": "别的一段", "alien": ""}
    with pytest.raises(ValueError, match="disagree"):
        phrases(observed, refs, [], checks)


def test_views_are_lossless_and_tampering_is_detected(tmp_path):
    source = Image.new("RGB", (4, 7), "blue")
    name = store_image(tmp_path, source)
    assert store_image(tmp_path, source) == name
    assert store_image(tmp_path, source.resize((7, 4))) != name
    Image.new("RGB", (4, 7), "red").save(tmp_path / name)
    with pytest.raises(ValueError, match="differs"):
        store_image(tmp_path, source)


def test_render_keeps_the_output_as_plain_text():
    template = (
        Path(__file__).resolve().parents[2] / "scripts/inspect_margin_exchange.html"
    ).read_text()
    data = [{"text": "문字 </script><em>unexpected</em>"}]
    page = render(template, data)
    body = page.split('type="application/json">')[-1].split("</script>")[0]
    assert json.loads(body) == data
    assert "<em>unexpected" not in page and "innerHTML" not in page
    with pytest.raises(ValueError):
        render(template, [])
