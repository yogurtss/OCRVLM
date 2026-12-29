from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ocr_mech.interventions import glyph_calibration as probe
from ocr_mech.metrics.glyph_calibration import disposition, possible_targets, summarize


class Tokenizer:
    alphabet = ["这是", "这时", "一", "二", "段", "断", "文", "闻", "本", "，", "文书"]

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(self.alphabet[j] for j in ids)


def trial(index=2, other="二", scores=(4, -1, 0, 1, -3, 3)):
    return dict(index=index, other=other, scores=list(scores), gap=0.4)


def test_candidates_retain_merged_token_and_sort_distinct_positions():
    ids = [0, 2, 4, 6, 8]
    pairs = [(0, 1, 1), (2, 3, 0), (4, 5, 1), (6, 7, 1), (8, 9, 0)]
    found = probe.competing(Tokenizer(), "这是一段文本", ids, pairs)
    assert found["ambiguous"] == 5 and found["available"] == 4
    assert [p["index"] for p in found["candidates"]] == [2, 1, 3]
    assert found["candidates"][1]["other"] == "时"


def test_ignore_alignment_drift_distant_runner_up_and_special_ids():
    pairs = [(1, 0, 0), (2, 3, 3), (4, 5, 1), (6, 10, 0)]
    found = probe.competing(Tokenizer(), "这是一段文", [0, 2, 4, 6], pairs, special=[5])
    assert found == dict(ambiguous=1, available=0, candidates=[], drift=1)
    with pytest.raises(ValueError):
        probe.competing(Tokenizer(), "一", [2], [(2, 3, -0.1)])


def test_shifted_controls_and_extreme_width():
    im = Image.new("RGB", (8, 4), "white")
    im.paste((0, 0, 0), (0, 0, 2, 4))
    raw, left, right, blank = probe.shifted_windows(im, (0, 0, 4, 4), "white", side=12)
    assert raw.getpixel((4, 4)) == left.getpixel((7, 4)) == (0, 0, 0)
    assert raw.getpixel((7, 4)) == left.getpixel((4, 4)) == (255, 255, 255)
    assert right.tobytes() == blank.tobytes()
    extreme = probe.shifted_windows(Image.new("RGB", (2, 900)), (0, 0, 2, 900), "white")
    assert all(p.size == (96, 96) for p in extreme)


def test_single_token_uses_last_prompt_state():
    x = torch.tensor([[[3.0, 0, 0], [0, 2.0, 5.0]]])
    ctx = SimpleNamespace(
        prepare=lambda *_: None,
        visual=lambda _: (x, torch.arange(2).view(1, 2)),
        lm=lambda **kwargs: SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"]),
        head=lambda h: h,
    )
    assert probe.top_two(ctx, None, [2]) == [(2, 1, 3.0)]


def test_blank_midpoint_and_shift_controls_are_independent():
    row = trial(scores=(3, 0, 0, 4, 0, 2))
    decisions = probe.rules(row)
    assert decisions["calibrated_shift"] and not decisions["empty_offset"]
    assert not decisions["both_rendered"] and decisions["with_history"]
    row["scores"][1] = 1.01
    assert not probe.rules(row)["calibrated_shift"] and probe.rules(row)["calibrated"]
    row["scores"] = [8, -1, -1, 0, 5, 4]
    assert not probe.rules(row)["calibrated"] and probe.rules(row)["local"]
    row["scores"][-1] = float("nan")
    with pytest.raises(ValueError):
        probe.rules(row)


def test_whole_line_selection_preserves_unrelated_text():
    text = "这是一段文本。"
    rec = dict(candidates=[trial(), trial(3, "断"), dict(index=4, other="闻", skipped="width")])
    out = probe.choices(text, rec)
    assert out["second"] == out["calibrated_shift"] == "这是二断文本。"
    with pytest.raises(ValueError):
        probe.choices(text, dict(candidates=[trial(), trial()]))
    with pytest.raises(ValueError):
        probe.choices(text, dict(candidates=[trial(other="。")]))


def test_reference_diagnostics_distinguish_alignment_and_neither():
    assert possible_targets("甲甲", "甲", 0) == {None, "甲"}
    assert disposition("甲乙", "甲", 1, "丙") == ("same", "insertion")
    assert disposition("甲乙", "甲丙", 1, "丁") == ("same", "neither")
    assert disposition("甲乙", "甲丙", 1, "丙") == ("improved", "second_true")
    assert disposition("甲乙", "甲乙", 1, "丁") == ("worsened", "first_true")


def test_count_all_unchanged_and_ineligible_rows():
    rows = [
        dict(sample_id=k, task="text", group_id=k, source="casia_hwdb2", gt="这是二段文本")
        for k in ("a", "b")
    ]
    base = {k: dict(pred="这是一段文本") for k in ("a", "b")}
    obs = {
        "a": dict(drift=0, ambiguous=1, available=1, candidates=[trial()]),
        "b": dict(skipped="line", candidates=[]),
    }
    table = {r["method"]: r for r in summarize(rows, base, obs)}
    assert set(table) == {"baseline", *probe.METHODS}
    score = table["calibrated_shift"]
    assert score["n"] == 2 and score["ar"] == pytest.approx(11 / 12)
    assert score["line_skips"] == score["slot_second_true"] == score["rescued"] == 1
    del obs["b"]
    with pytest.raises(ValueError):
        list(summarize(rows, base, obs))
