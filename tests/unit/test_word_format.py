import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from ocr_mech.config import digest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import check_word_format as trial


UNDERLINE = r"\(\underline{\text{Page}}\)"


def read(text, cut=False):
    return dict(pred=text, truncated=cut)


@pytest.mark.parametrize(
    "raw,aux,gap,answer",
    [
        (read("aBc"), "ABC", None, "ABC"),
        (read("p a g e"), "Page", None, "Page"),
        (read("AA", True), "aa", None, "AA"),
        (read(UNDERLINE), "PAGE", None, "Page"),
        (read(UNDERLINE, True), "PAGE", None, UNDERLINE),
        (read("X" + UNDERLINE), "XPAGE", None, "X" + UNDERLINE),
        (read("P2"), "p2", None, "P2"),
        (read("école"), "ÉCOLE", None, "école"),
        (read("baD"), "BED", read("BED"), "baD"),
        (read("baD"), "beD", read("beD"), "beD"),
        (read("baD"), "beD", read("beD", True), "baD"),
        (read("age"), "Page", read("P age"), "Page"),
        (read(""), "a", None, ""),
    ],
)
def test_must_preserve_letters_after_the_one_retry_decision(raw, aux, gap, answer):
    result = trial.outputs(raw, aux, gap)
    assert result["format_once"] == answer
    for k in ("case_after", "strip_only", "format_once"):
        assert trial.canonical(result[k]) == trial.canonical(result["gap_once"])


def test_missing_extra_word_cannot_be_a_negative_vote():
    with pytest.raises(ValueError, match="required second"):
        trial.outputs(read("Book"), "Boak", None)


@pytest.mark.parametrize("raw,proposal,answer,extra", [
    ("BOOK", "Book", "Book", False),
    (UNDERLINE, "Page", "Page", False),
    ("trial", "trail", "trial", False),
    ("Page", "Pake", "Page", True),
])
def test_no_new_reads_needed_to_restore_format(monkeypatch, raw, proposal, answer, extra):
    image = Image.new("RGB", (60, 20))
    calls = []

    def retry(ctx, item):
        assert item is image
        calls.append("retry")
        return read("not confirmed")

    monkeypatch.setattr(trial.case, "native", lambda ctx, img: read(raw))
    monkeypatch.setattr(trial.word_literal, "read_gap", retry)
    assert trial.transcribe(None, SimpleNamespace(read=lambda im: (proposal,)), image) == answer
    assert calls == ["retry"] * int(extra)


def test_score_same_words_and_retain_format_losses():
    rows = [dict(sample_id=i, gt=word, group_id=1, kind="letters", alternative=None)
            for i, word in enumerate(["AA", "Bb", "Page"])]
    results = [trial.outputs(read(x), y, None) for x, y in
               [("aa", "AA"), ("Bb", "bb"), (UNDERLINE, "Page")]]
    items = list(trial.scores(rows, results))
    assert len(items) == 7
    combined = items[-1]
    assert (combined["n"], combined["groups"], combined["canonical_exact"]) == (3, 1, 3)
    assert (combined["rescued"], combined["harmed"], combined["exact"]) == (2, 1, 2)
    with pytest.raises(ValueError, match="distinct"):
        list(trial.scores(rows + [rows[0]], results + [results[0]]))


def test_refuse_changed_source(tmp_path):
    file = tmp_path / "sample.json"
    file.write_text(json.dumps({"pred": "book"}))
    expected = {str(file): digest(file)}
    assert trial.verified(file, expected, {}) == {"pred": "book"}
    file.write_text(json.dumps({"pred": "Book"}))
    with pytest.raises(ValueError, match="Source changed"):
        trial.verified(file, expected, {})
