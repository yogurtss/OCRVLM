import pytest

from ocr_mech.interventions.word_length import choices, inserted_letter


def reads(raw, candidate, *, gap=None, truncated=False):
    items = dict(raw=raw, gap=gap or candidate, reverse=candidate[1:] + " " + candidate[:1],
                 left=candidate[:1], right=candidate[1:], spaced=" ".join(candidate))
    return {k: dict(pred=v, truncated=truncated and k == "raw") for k, v in items.items()}


@pytest.mark.parametrize("a,b,ch", [
    ("oo", "foo", "f"), ("fo", "foo", "o"), ("foo", "froo", "r"),
    ("foo", "food", "d"), ("foo", "FOOD", None), ("foo", "foo-", None),
    ("foo", "foo3", None), ("foo", "flo", None), ("foo", "fóoo", None), ("", "B", None),
])
def test_exactly_one_insertion(a, b, ch):
    assert inserted_letter(a, b) == ch


def test_extend_only_on_vote_and_gap_and_letters():
    result = choices(reads("cementaries", "cemmentaries"))
    assert result["confirmed"] == "cementaries"
    assert result["confirmed_insert"] == result["confirmed_edit"] == "cemmentaries"
    for trial in (
        reads("cat", "cats", gap="cat"), reads("cat", "cats", truncated=True),
        reads("90", "9B0"), reads("Fo", "fOo"), reads("dog", "doggy"), reads("a1", "a1a"),
    ):
        out = choices(trial)
        assert out["confirmed_insert"] == out["confirmed_edit"] == out["raw"]


def test_deletion_control_and_original_same_case_substitution():
    delete = choices(reads("ffoo", "foo"))
    assert delete["confirmed_insert"] == "ffoo" and delete["confirmed_edit"] == "foo"
    replace = choices(reads("pat", "pet"))
    assert replace["confirmed"] == replace["confirmed_insert"] == replace["confirmed_edit"] == "pet"
