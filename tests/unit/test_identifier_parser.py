from types import SimpleNamespace
from pathlib import Path

from PIL import Image
import pytest

from ocr_mech.interventions.identifier_parser import parse, scan, standardize

LABELS = ("[4]", "[7]")


def test_do_not_normalize_body_or_similar_identifiers():
    text = "【4】 Ｆoo，“①”【５】[47]（7）\n［７］ 中文,４"
    expected = ["Ｆoo，“①”【５】[47]（7）", "中文,４"]
    assert parse(text, LABELS) == expected
    assert parse(text, LABELS[::-1]) == expected[::-1]
    assert parse("4 first\n7 second", LABELS) == ["", ""]
    assert standardize("【4] [7】", LABELS) == "【4] [7】"
    with pytest.raises(ValueError):
        standardize("[3]", ["[??]"])


def test_scan_performs_one_decode_and_preserves_raw():
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
    if not font.is_file():
        pytest.skip("Need local monospaced font")
    raw = "【７】 上行\n【4】 下行"
    calls = []

    def greedy(batch, limit):
        calls.append((len(batch), limit))
        yield dict(pred=raw, truncated=True)

    context = SimpleNamespace(prepare=lambda images, task: images, greedy=greedy)
    out = scan(context, Image.new("RGB", (401, 150)), (42, 112), LABELS[::-1], font)
    assert out == dict(rows=["上行", "下行"], raw=raw, truncated=True)
    assert calls == [(1, 160)]
