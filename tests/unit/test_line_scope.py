from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocr_mech.interventions import scoped_fusion
from ocr_mech.interventions.edge_replay import earlier_stop, onset, shared_band, two_rows, window
from ocr_mech.interventions.line_scope import (
    Band,
    compact,
    dominant_band,
    letters,
    match_window,
    reconcile,
    suspect,
)
from ocr_mech.metrics.behavior import edit_grid
from ocr_mech.metrics.evidence import ablate


def brute_force(text, query):
    choices = []
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            cost = divmod(edit_grid(text[i:j], query)[-1][-1], j - i + len(query) + 1)
            choices.append((cost, i, j))
    best, i, j = min(choices)
    if i < j and sum(c == best for c, *_ in choices) == 1:
        return i, j, best[0]


def test_window_matches_exhaustive_alignment_and_refuses_ties():
    strings = ["".join(s) for n in range(5) for s in product("ab", repeat=n)]
    for a, b in product(strings, repeat=2):
        assert match_window(a, b) == brute_force(a, b)
    assert match_window("两次 并且两次", "两次") is None
    assert match_window("头\nＡ 乙，尾", "A乙,") == (2, 6, 0)


def test_only_the_ends_may_change_and_direction_needs_two_readings():
    line = "今日实验继续做下去"
    before = "上面一行\n" + line + "。\n下方笔迹"
    text, trace = reconcile(before, line, "今日实验继读做下去")
    assert text == line + "。" and trace["action"] == "trim"
    assert reconcile(before, before, line) is None
    assert reconcile(line, line + "直至日落", line + "直至日落。") is None
    assert reconcile(line, "中" + line + "下方笔迹", "中" + line + "下方笔迹") is None
    full = line + "直至日落"
    assert reconcile(line, full, full)[0] == full
    assert reconcile(line, full, "今日实验继续做下来直至日落") is None
    assert reconcile(line + line, line, line) is None
    assert not suspect("三字短", full)
    assert letters("Ａ１，乙\n丙") == "A1乙丙"


def test_compaction_conserves_non_chinese_spacing_and_refuses_unsupported_edits():
    assert compact("手 写，\n原文", "手写，原文") == "手写，原文"
    assert compact("张 三 A B", "张三AB") == "张 三 A B"
    assert compact("错 字", "两个") == "错 字"
    assert compact("空 白", "空 白") == "空 白"


def make_line(second=True):
    image = Image.new("RGB", (680, 96), "white")
    pen = ImageDraw.Draw(image)
    for x in range(10, 654, 32):
        pen.rectangle((x, 14, x + 19, 34), "black")
        if second:
            pen.rectangle((x, 61, x + 19, 81), "black")
    return image


def test_band_masks_in_original_coordinates_and_two_intact_rows_veto():
    image = make_line()
    pixels = np.asarray(image)
    keep = Band(0.0, -0.1, 0.5, 0, 0.5)
    masked = np.asarray(keep.isolate(image))
    np.testing.assert_array_equal(masked[:48], pixels[:48])
    assert np.all(masked[48:] == 255)
    assert two_rows(image) and not two_rows(make_line(False))
    assert not shared_band(image, "正文记录" * 9, vars(keep))
    assert dominant_band(image, "一行" * 10).secondary
    assert dominant_band(Image.new("RGB", (600, 90), "white"), "清楚文字") is None


def test_unneeded_or_ambiguous_reads_are_never_sent_to_the_auxiliary_reader():
    line = "一二三四五六七八九十" * 2
    for base in (line, line + "\n" + line):
        proposed, trace = scoped_fusion.propose_scope(make_line(), base, line, pytest.fail)
        assert proposed is None
        assert not trace or trace["reason"] == "multiple_bands"


def test_width_vote_requires_width_equivalence_and_the_selected_content_context():
    record = dict(
        line_read="乙，！",
        regions=[(0, 1, 0, 1), (1, 2, 1, 2), (2, 3, 2, 3)],
        content=1,
        selected=1,
        scores=[0, 0, 5, 1, 10, 20, 30, 40],
    )
    # An exclamation mark cannot substitute for a question mark. The margin
    # for the comma must be computed after the letter edit has been fixed.
    assert scoped_fusion.width_selection("甲,?", record, 1.0) == 1
    record["scores"][3] = 2.0
    assert scoped_fusion.width_selection("甲,?", record, 1.0) == 3


def test_scope_budget_and_round_trip_refusals(monkeypatch):
    original = "一二三四五六七八九十"
    image = make_line(False)
    cached = dict(pred=original, n_tokens=4, at_limit=False)
    ctc = SimpleNamespace(read=lambda _: (original + "十一十二十三", None))
    tok = SimpleNamespace(decode=lambda *a, **kw: "不同")
    context = SimpleNamespace(encode=lambda _: [1], tok=tok)
    monkeypatch.setattr(
        scoped_fusion,
        "propose_scope",
        lambda *a: (original + "更多", dict(isolated=original + "更多")),
    )
    for budget in (1, 20):
        pred, n, info = scoped_fusion.scoped_read(
            context, ctc, image, cached, budget, spans={}, cover_budget=16
        )
        assert pred == original and n == 4 and info["reason"] == "encoding"
        assert info["triggers"] == 0


def test_earlier_reversal_cannot_remove_the_start_of_the_retained_row():
    base = "额外片段" + "这是中间一整行内容" + "额外尾巴"
    tok = SimpleNamespace(decode=lambda ids, **kw: "".join(ids))
    ids = list(base)
    a, b = [-2.0] * len(ids), [-0.1] * len(ids)
    b[4], b[-4] = 2.0, 4.0
    assert earlier_stop(tok, base, ids, a, b) == ("额外片段", 4)
    assert earlier_stop(tok, base, ids, a, a)[0] == base
    assert onset(base, "这是中间一整") == (4, 10)
    text, end, left = window(tok, base, ids, a, b, "这是中间一整")
    assert text == "这是中间一整行内容" and end == len(base) - 4 and left == 4
    assert window(tok, base, ids, a, b, "额外")[0] == base
    with pytest.raises(ValueError, match="trajectory"):
        earlier_stop(tok, "另一个原读", ids, a, b)
    with pytest.raises(ValueError, match="Misaligned"):
        earlier_stop(tok, base, ids, a[:-1], b)


def test_ablations_keep_refusals_and_reject_missing_ids():
    originals = {"a": {"pred": "原读"}, "b": {"pred": "第一\n更长的一行"}}
    out = ablate(originals, originals, originals, 1.0)
    assert all(set(rows) == set(originals) for rows in out.values())
    assert out["longest_raw"]["b"]["pred"] == "更长的一行"
    assert out["scope_only"] == originals
    with pytest.raises(ValueError, match="Mismatched"):
        ablate(originals, originals, {}, 1.0)
