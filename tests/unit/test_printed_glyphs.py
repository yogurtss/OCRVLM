from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from ocr_mech.metrics import printed_glyphs as glyph


class Characters:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text)

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(tokens)


def test_whitespace_is_not_part_of_alignment_and_survives_a_change():
    text = "陌 生\n又见晴天。"
    output = list(glyph.proposals(text, [dict(text="陌 生", rect=[0]*4),
                                       dict(text="又见睛天。", rect=[0]*4)]))
    item, = output
    assert text[item["pos"]] == item["old"] == "晴"
    assert not glyph.anchors(item)
    assert not list(glyph.proposals(text[:-1], [dict(text=text)]))
    info = dict(item, evidence=None)
    assert glyph.apply(text, [info], "guarded", Characters(), 90)["pred"] == text
    assert glyph.apply(text, [info], "copy", Characters(), 90)["pred"] == "陌 生\n又见睛天。"
    assert glyph.apply(text, [info], "copy", Characters(), len(text))["refused"]
    with pytest.raises(ValueError, match="Unaligned"):
        glyph.apply(text, [info, info], "copy", Characters(), 90)


def test_one_changed_character_never_becomes_an_anchor_for_another():
    text = "三月以后到上海去参加培训活动"
    chars = text.replace("上海", "海上")
    items = list(glyph.proposals(text, [dict(text=chars, rect=(0, 0, len(text)*20, 20))]))
    assert len(items) == 2
    for item in items:
        aq = glyph.anchors(item)
        assert 4 <= len(aq) <= 6 and min(aq) < item["index"] < max(aq)
        assert not set(aq) & {4, 5, 6, 7}
        assert not glyph.anchors(dict(item, rect=(0, 0, 45, 20)))
        assert not glyph.anchors(dict(item, source="1"+text[1:]))


def test_informative_shift_or_bad_font_vetoes_otherwise_agreeing_output():
    item = dict(fit=.7, reference=.4, alternative=.7, margin=.3, cosine=.55,
                left=.32, left_new=.71, right=.04)
    assert glyph.allowed("native", item)
    assert glyph.allowed("shifted", item)
    assert not glyph.allowed("guarded", item)
    assert glyph.allowed("guarded", dict(item, left=-.99))
    assert not glyph.allowed("native", dict(item, fit=.54))
    assert not glyph.allowed("native", dict(item, alternative=.44))


def test_position_and_transform_do_not_use_the_contested_characters():
    text = "要求全体同学完成阅读复习任务"
    row = dict(text=text.replace("完", "兑"), rect=(0, 0, 20*len(text), 20))
    line, = glyph.proposals(text, [row])
    positions = glyph.anchors(line)
    ink = np.random.default_rng(52).random((20, 20*len(text)), dtype=np.float32)
    before = glyph.patches(ink, line, positions, glyph.SEARCH)
    x = line["index"]*20
    ink[:, x:x+20] = 0
    assert np.array_equal(before, glyph.patches(ink, line, positions, glyph.SEARCH))
    aa = glyph.normalize(np.ones((2, 20, 20)))
    assert aa.shape == (2, 400) and np.isfinite(aa).all() and (aa == 0).all()


def test_glyph_swap_keeps_registration_and_reverses_both_scores():
    fontpath = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if not fontpath.exists():
        pytest.skip("Local Chinese face unavailable")
    text = "清晨出门带上两个水杯再去学校"
    other = text.replace("两", "雨")
    line = (0, 0, len(text)*24, 26)
    image = Image.new("L", (line[2], line[3]), 255)
    font = ImageFont.truetype(str(fontpath), size=24)
    ImageDraw.Draw(image).text((0, -3), text, fill=0, font=font)
    bank = [glyph.Typeface(fontpath)]
    a, = glyph.examine(image, text, [dict(text=other, rect=line)], bank)
    b, = glyph.examine(image, other, [dict(text=text, rect=line)], bank)
    p, q = a["evidence"], b["evidence"]
    assert p["fit"] == q["fit"] and p["transform"] == q["transform"]
    assert p["reference"] == q["alternative"] and p["margin"] == -q["margin"]
    assert p["reference"] > p["alternative"]
    assert not glyph.allowed("guarded", p)
    assert glyph.allowed("guarded", q)
