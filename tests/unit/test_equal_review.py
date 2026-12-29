import sys
from pathlib import Path

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
import compare_equal_review as run


def test_equal_review_keeps_tokenizers_and_images_separate(tmp_path):
    class Reader:
        def __init__(self, label):
            self.label = label
            self.calls = []

        def review(self, image, text):
            self.calls.append((image.size, text))
            return dict(pred=self.label+text, geometry_edits=[], edits=[], shaped=text)

    plain, vlm = Reader("pure"), Reader("vlm")
    image = tmp_path/"tiny.png"
    Image.new("RGB", (10, 6), "white").save(image)
    starts = dict.fromkeys(run.READERS, "same")
    expected = dict.fromkeys(run.PRIMARY, "vlmsame")
    memo = {}
    a = run.review(vlm, plain, image, starts, expected, memo)
    assert vlm.calls == plain.calls == [((10, 6), "same")]
    assert a["pp6_lines"]["pred"] == "puresame" and a["original"]["pred"] == "vlmsame"
    b = run.review(vlm, plain, image, starts, expected, memo)
    assert len(vlm.calls) == 2 and len(plain.calls) == 1
    verdict = run.check_shared(None, {"img": a})
    assert run.check_shared(verdict, {"img": b}) == verdict
    with pytest.raises(ValueError, match="depend"):
        run.check_shared(verdict, {"img": dict(b, pp6_votes=dict(pred="other"))})
    with pytest.raises(ValueError, match="earlier"):
        run.review(vlm, plain, image, starts, dict(expected, checked="other"), memo)
    with pytest.raises(ValueError, match="issing"):
        run.review(vlm, plain, image, {}, expected, memo)


def test_pp6_has_a_lossless_alphabet_without_borrowing_a_vlm():
    codec = run.Codepoints()
    text = "留白\n图中文字 est. ñ" * 75
    ids = codec.encode(text, add_special_tokens=False)
    assert len(ids) == len(text) > 512
    assert codec.decode(ids, skip_special_tokens=True) == text
