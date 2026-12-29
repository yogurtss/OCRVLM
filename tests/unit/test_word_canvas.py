from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch


@pytest.fixture()
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import probe_word_canvas
    return probe_word_canvas


def test_aligns_by_group_and_pixel_location(study):
    word = dict(gt="cose", alternative="case")
    block = dict(group_id="p", meta=dict(crop_box=[60, 40, 220, 90]),
                 spans=[dict(visible="cose", prior="case", bbox_crop=[10, 7, 45, 22])])
    index = {("p", (70, 47, 105, 62)): word}
    assert study.match(block, index) == [(word, (10, 7, 45, 22))]
    word["alternative"] = "hint"
    with pytest.raises(ValueError, match="Inconsistent"):
        study.match(block, index)


def test_canvases_are_pixel_complements_and_original_is_preserved(study):
    image = Image.new("RGB", (40, 20), (55, 60, 70))
    box = (1, 8, 40, 15)
    image.paste((120, 20, 45), box)
    pixels = image.tobytes()
    views = study.canvases(image, box, sha256(image.crop(box).tobytes()).hexdigest())
    assert image.tobytes() == pixels
    for y in range(20):
        for x in range(40):
            keep, other = "isolated", "erased"
            if x < 1 or y < 8 or y >= 15:
                keep, other = other, keep
            assert views[keep].getpixel((x, y)) == image.getpixel((x, y))
            assert views[other].getpixel((x, y)) == (255, 255, 255)
    with pytest.raises(ValueError, match="pixels"):
        study.canvases(image, box, "wrong")
    with pytest.raises(ValueError, match="Invalid"):
        study.canvases(image, (0, 0, 42, 3), "wrong")


def test_grid_must_be_identical_before_the_decoder_is_run(study):
    def prepare(view, row):
        assert row == dict(task="text", sample_id="crop", source="unknown", quadrant="unknown")
        return {"image_grid_thw": torch.tensor([[1, 4, view]])}

    def decode(batch, task, limit, method):
        assert task == "text" and method == "baseline"
        return "word", 4, {}

    decoder = SimpleNamespace(adapter=SimpleNamespace(prepare=prepare), decode=decode)
    first = study.observe(decoder, 8, 4)
    assert first == dict(pred="word", at_limit=True, grid=[[1, 4, 8]])
    assert not study.observe(decoder, 8, 5, first["grid"])["at_limit"]
    with pytest.raises(ValueError, match="grid"):
        study.observe(decoder, 10, 5, first["grid"])


def test_each_word_keeps_its_own_negative_and_group(study):
    cases = []
    for i, text in enumerate(["sword", "word ward", "word."]):
        cases.append(dict(
            id=str(i), group="p", block_id="line", gt="word", alternative="ward",
            variants=dict(block=text, isolated="ward", erased="", word="word", word_raw="wo rd",
                          printed_agreement="word", block_check="ward", local_first="word",
                          pp6_block="word", pp6_word="word"),
            limits=dict(isolated=False, block=i == 1), drift=i < 2,
        ))
    results = {(r["reference"], r["method"]): r for r in study.score(cases)}
    row = results["block", "block"]
    assert (row["visible"], row["whole"], row["exact"], row["both"]) == (3, 2, 0, 1)
    assert row["at_limit"] == 1 and row["block_drift"] == 1 and row["drifted_targets"] == 2
    assert results["word_raw", "word"]["wins"] == 3
    assert results["block", "isolated"]["losses"] == 3
    assert results["block", "erased"]["neither"] == 3
    assert results["block", "local_first"]["groups"] == 1
    with pytest.raises(ValueError, match="distinct"):
        list(study.score(cases + cases))
