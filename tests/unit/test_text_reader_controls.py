from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import compare_text_readers as readers


class Context:
    def __init__(self):
        self.tok = self

    def encode(self, text):
        return list(text)

    def decode(self, ids, **kwargs):
        return "".join(ids)


def word(line, votes):
    return [dict(text="box "+line, words=[dict(line=line, span=[4, 8], box=[0, 0, 8, 4],
                 **dict(zip(("raw", "rgb", "bgr", "gap", "spaced"), votes, strict=True)))])]


def test_standalone_blank_does_not_silently_use_the_original_vlm():
    actual = readers.controls(Context(), "box some", [], 100)
    assert actual == dict(pp6_lines="", pp6_votes="", copy_agreement="box some", copy_votes="box some")


def test_voting_and_line_agreement_have_different_information_and_budgets():
    strips = word("sone", ["some"]*5)
    results = readers.controls(Context(), "box sope", strips, 100)
    assert results == dict(pp6_lines="box sone", pp6_votes="box some",
                           copy_agreement="box sope", copy_votes="box some")
    result = readers.controls(Context(), "box sope", strips, 8)
    assert result["copy_votes"] == "box sope" and result["pp6_votes"] == "box some"
    agreed = readers.controls(Context(), "box sope", word("sone", ["sone"]*5), 10)
    assert agreed["copy_agreement"] == "box sone"


def test_word_bgr_only_control_cannot_create_a_vote():
    votes = word("some", ["plan", "sone", "sone", "sone", "slab"])
    actual = readers.controls(Context(), "box some", votes, 50)
    assert set(actual.values()) == {"box some"}


def test_empty_lines_keep_their_result_without_a_second_read(tmp_path):
    path = tmp_path/"empty.png"
    Image.new("RGB", (62, 17), "white").save(path)
    recorded = []
    reader = SimpleNamespace(read=lambda im: (recorded.append(im.size) or "", None))
    obs = readers.observe(reader, "line", path)
    assert not obs["masked"] and obs["raw"] == obs["pred"] == ""
    assert recorded == [(62, 17)]
    with pytest.raises(ValueError, match="only supports"):
        readers.observe(reader, "table", path)
