import numpy as np
import pytest
from PIL import Image

from ocr_mech.interventions.han_gaps import apply, decisions, encode, views


def test_gap_conserves_column_and_photometric_mass():
    image = Image.fromarray(np.random.default_rng(7).integers(0, 220, (11, 50, 3), dtype=np.uint8))
    for x in (0, 20, 40):
        a, b, c, d = map(np.asarray, views(image, 5, (x, 0, x + 10, 11)))
        for left, right in ((a, b), (c, d)):
            assert left.shape == right.shape == (11, 60, 3)
            assert np.array_equal(np.sort(left, axis=1), np.sort(right, axis=1))
            assert np.array_equal(left[:, x + 5 : x + 15], right[:, x + 5 : x + 15])
        assert np.array_equal(a[:, x + 5 : x + 15], np.asarray(image)[:, x : x + 10])
        assert np.all(c[:, x + 5 : x + 15] == c[0, 0])
    with pytest.raises(ValueError):
        views(image, 0, (0, 0, 7, 11))


def trial(i):
    return dict(
        index=i,
        ctc=3,
        original=-10,
        glyph=4,
        scores={name: dict(full=[0, 3, 0, -2]) for name in ("literal", "space", "boundary")},
    )


def test_no_position_is_updated_twice_and_rejected_rows_keep_their_text():
    base = "好的今天天气"
    other = "坏的明天天气"
    data = [trial(0), trial(2)]
    assert apply(base, other, data)["gap_local"] == other
    assert apply(base, other, data)["pad_local"] == base
    assert set(apply(base, other, []).values()) == {base}
    with pytest.raises(ValueError):
        apply(base, other, [trial(0), trial(0)])
    data[0]["scores"]["space"]["full"][3] = 2
    assert apply(base, other, data)["gap_local"] == "好的明天天气"
    assert decisions(data[0])["gap_only"]
    with pytest.raises(ValueError):
        decisions(dict(data[0], ctc=float("nan")))


class Stub:
    @property
    def tok(self):
        return self

    def encode(self, s):
        return [s]

    def decode(self, ids, skip_special_tokens):
        return "".join(ids)


def test_boundaries_keep_the_original_chinese_text():
    paths = encode(Stub(), "仅有这一个字", 2)
    assert paths == dict(
        literal=["仅有这一个字"], space=["仅有 这 一个字"], boundary=["仅有", "这", "一个字"]
    )
    assert encode(Stub(), "仅有这一个字", 0)["space"] == ["仅 有这一个字"]
