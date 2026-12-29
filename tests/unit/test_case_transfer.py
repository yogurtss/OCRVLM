import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from ocr_mech.metrics import case_transfer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from probe_case_transfer import case_candidate, decisions, single, transcribe


def read(text, cut=False):
    return dict(pred=text, truncated=cut)


@pytest.mark.parametrize(
    "raw,word,ok",
    [(read("a bc"), "ABC", True), (read("Book"), "book", True),
     (read("Title"), "Title", False), (read("ÉCOLE"), "école", False),
     (read("a1"), "A1", False), (read("word"), "worn", False),
     (read("abc", True), "ABC", False), (read(""), "", False)],
)
def test_case_disagreement_is_restricted_to_ascii_letters(raw, word, ok):
    assert case_candidate(raw, word) is ok
    assert single(raw, read(word, True)) == "".join(raw["pred"].split())


@pytest.mark.parametrize("method", ["case_only", "case_gap", "vlm_pad", "vlm_gap"])
@pytest.mark.parametrize(
    "raw,aux,middle,pad,redo",
    [("abC", "ABC", "a b C", "abc", False), ("dook", "book", "b o o k", "DoOk", True),
     ("x3", "X3", "x 3", "text", False), ("test", "same", "sand", "TEST", True)],
)
def test_online_policy_requires_no_correct_answer(monkeypatch, method, raw, aux, middle, pad, redo):
    import probe_case_transfer as driver

    predictions, count = decisions(read(raw), aux, read(middle), read(pad))
    assert count["case_gap_reads"] == int(redo)
    trace = [raw, pad if method == "vlm_pad" else middle]
    calls = []

    def next_read(ctx, image):
        calls.append(image.size)
        return read(trace.pop(0))

    monkeypatch.setattr(driver, "native", next_read)
    reader = SimpleNamespace(read=lambda _: (aux,)) if method.startswith("case") else None
    text = transcribe(None, Image.new("RGB", (92, 25)), method, reader)
    assert text == predictions[method]
    assert len(calls) == 1 + int(method.startswith("vlm") or (method == "case_gap" and redo))
    if len(calls) == 2:
        assert calls[1] == (112, 25)


def test_case_comparisons_are_grouped_and_predeclared():
    rows = [
        dict(sample_id=i, gt=x, group_id=i // 2, alternative=None)
        for i, x in enumerate(["AA", "Bb", "cc", "dD"])
    ]
    data = {i: decisions(read(w), w.upper(), read(w), read(w))[0]
            for i, w in enumerate(["aa", "bb", "cc", "dd"])}
    results = [dict(model="test", **v) for v in case_transfer.compare(rows, data)]
    assert {s["form"] for s in results} == {"all", "upper", "lower", "title", "mixed"}
    main = [v for v in results if "probability" in v]
    assert len(main) == 3 and all(r["groups"] == 2 for r in main)
    control = next(r for r in main if r["method"] == "case_only")
    assert control["case_gained"] == control["case_lost"] == 1
    assert control["folded_before"] == control["folded_after"] == 4
    with pytest.raises(ValueError, match="primary"):
        case_transfer.adjust(results + main, ["test"])
    case_transfer.adjust(results, ["test"])
    assert all(r["p_holm"] == 1 for r in main)
