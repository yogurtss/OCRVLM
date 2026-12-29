import unicodedata

import numpy as np
from PIL import Image

from ocr_mech.metrics import comma_width as style


def test_commas_do_not_replace_content_or_decimal_separators():
    text = "试验,第一, 1,000 字。x，y，行"
    full = style.comma_width(text, -1)
    assert full == "试验，第一， 1,000 字。x，y，行"
    assert style.comma_width(text, 1) == "试验,第一, 1,000 字。x，y,行"
    assert style.comma_width(text, 0) == text
    for s in (text, full):
        assert unicodedata.normalize("NFKC", s) == unicodedata.normalize("NFKC", text)


def test_exclude_self_and_respect_abstentions():
    assert style.vote("1,2,3，") == 1
    assert style.vote("a，b,c") == 0
    assert style.convention(18, 6) == 1
    assert style.convention(18, 5) == 0
    assert style.convention(17, 7) == 0
    assert style.leave_one_out([1] * 18 + [-1] * 7) == [0] * 18 + [1] * 7


def test_gallery_ignores_unrelated_features_and_handles_constant_dimensions():
    feature = style.descriptor(Image.new("RGB", (15, 4), "white"))
    assert np.isfinite(feature).all()
    bank = [[0, 1]] * 64 + [[3, 1]] * 64
    texts = [1] * 64 + [-1] * 64
    x = list(style.gallery_votes(bank, texts, [[0, 1], [3, 1]]))
    assert [r["gallery"] for r in x] == [1, -1]
    assert [r["global_vote"] for r in x] == [0, 0]
