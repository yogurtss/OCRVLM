from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ocr_mech.data.word_controls import choose_controls, overlap
from ocr_mech.interventions.word_repair import choices, observe, same_case, transcribe
from ocr_mech.metrics.word_repair import assess


def observations(raw="font", gap="fonm", spaced="fonm", reverse="", parts="font"):
    return {
        name: dict(pred=text, truncated=False)
        for name, text in dict(
            raw=raw, gap=gap, spaced=spaced, reverse=reverse, left=parts[:2], right=parts[2:]
        ).items()
    }


def test_only_case_preserving_edit_with_gap_support_and_unique_vote():
    assert same_case("tO.", "tQ.") and not same_case("tea", "Tea")
    assert not same_case("abc1", "abc2") and not same_case("工", "王")
    assert choices(observations())["confirmed"] == "fonm"
    assert choices(observations(reverse="nt fo"))["confirmed"] == "font"
    assert choices(observations(gap="font", parts="fonm"))["confirmed"] == "font"
    assert choices(observations(gap="fonM", spaced="fonM"))["confirmed"] == "font"
    assert choices(observations(gap="forts", spaced="forts"))["confirmed"] == "font"
    truncated = observations()
    truncated["raw"]["truncated"] = True
    assert choices(truncated)["confirmed"] == "font"
    truncated = observations()
    truncated["gap"]["truncated"] = True
    assert choices(truncated)["confirmed"] == "font"


def test_five_direct_passes_share_a_batch_without_padding_control_or_extra_reader():
    calls = []

    def prepare(inputs, task):
        assert task == "text"
        calls.append(len(inputs))
        return dict(image_grid_thw=torch.ones(len(inputs), 3))

    def greedy(batch, limit):
        assert limit == 48
        for word in (
            ["font"] if len(batch["image_grid_thw"]) == 1 else ["fo nm", "", "fo", "nt", "f o n m"]
        ):
            yield dict(pred=word, truncated=False)

    ctx = SimpleNamespace(prepare=prepare, greedy=greedy)
    image = Image.new("RGB", (36, 17), "white")
    assert transcribe(ctx, image) == "fonm" and calls == [1, 5]
    assert "padded" not in observe(ctx, image)


def test_distinct_image_controls_and_no_box_leakage():
    assert not overlap((0, 0, 10, 50), (10, 0, 12, 1))
    assert overlap((0, 0, 10, 50), (9, 3, 13, 20))
    boxes = [dict(text="word", box=[10 * i, 2, 10 * i + 8, 14]) for i in range(10)]
    boxes.extend([boxes[0], dict(text="12345", box=[1, 20, 60, 32])])
    first = list(choose_controls(boxes, "file", (110, 60)))
    assert len(first) == len(set(first)) == 5
    assert list(choose_controls(boxes[::-1], "file", (110, 60))) == first


def test_scoring_does_not_pool_ordinary_and_corrupted_controls():
    data = [
        dict(sample_id="a", gt="fonm", alternative="font", kind="letters", group_id="x"),
        dict(sample_id="b", gt="font", alternative=None, kind="numbers", group_id="x"),
    ]
    same = [observations()] * 2
    scores = list(assess(data, same, [choices(o) for o in same], ["fonm", "font"]))
    kept = [s for s in scores if s["method"] == "confirmed" and s["reference"] == "raw"]
    assert len(kept) == 3
    assert kept[0]["groups"] == kept[0]["harmed"] == kept[0]["rescued"] == 1
    assert kept[0]["delta"] == 0
    with pytest.raises(ValueError):
        list(assess(data, []))
    with pytest.raises(ValueError):
        list(assess(data[:1] * 2, same))
