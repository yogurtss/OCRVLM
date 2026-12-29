import pytest

from ocr_mech.metrics import target_spelling as audit


SPAN = dict(visible="tost", prior="test", bbox_crop=[10, 10, 30, 20])
EDIT = dict(start=2, end=6, old="test", new="tost", box=[12, 10, 28, 20])


def test_literal_matching_with_punctuation_and_case():
    assert audit.occurrences("Atost tost, tossing tostz Tost", "tost") == [(6, 10)]
    assert audit.occurrences("tost xtost. tost.", "tost.") == [(12, 17)]
    assert audit.occurrences("(x+y) (x+y).", "x+y") == [(1, 4), (7, 10)]


def test_target_must_be_created_at_the_edited_position():
    good = audit.count([SPAN], "a test!", "a tost!", [EDIT])
    assert good["position"] == good["iou_half"] == good["gained"] == good["only"] == 1
    other = audit.count([SPAN], "a test!", "a tost!", [dict(EDIT, box=[31, 10, 41, 20])])
    assert other["gained"] == 1 and other["position"] == 0 and other["outside"] == 1
    old = audit.count([SPAN], "a test tost", "a tost tost", [EDIT])
    assert old["position"] == old["gained"] == 0 and old["whole"] == 1
    changed = audit.count([SPAN], "a test!", "a tost?", [EDIT])
    assert changed["nonlocal_output"] == changed["gained"] == 1 and changed["position"] == 0


def test_remove_identical_from_audit_not_official_presence():
    r = audit.count([dict(SPAN, prior="tost"), SPAN], "a test!", "a tost!", [EDIT])
    assert r["official"] == r["labels"] == 2
    assert r["distinct"] == r["identical"] == r["only"] == r["position"] == 1


def test_two_ambiguous_claims_are_not_counted_as_two_repairs():
    both = audit.count([SPAN, SPAN], "a test", "a tost", [EDIT])
    assert both["ambiguous"] == both["gained"] == 2 and both["position"] == 0
    with pytest.raises(ValueError):
        audit.count([SPAN], "a test", "a tost", [dict(EDIT, old="rest")])


def test_group_intervals_exclude_labels_without_a_distinction():
    rows = [dict(sample_id="a", group_id="p", spans=[SPAN]),
            dict(sample_id="b", group_id="q", spans=[dict(SPAN, prior="tost")])]
    item = dict(texts=dict(baseline="a test", checked="a tost"), edits=[EDIT])
    _, checked = audit.evaluate(rows, {"a": item, "b": item})
    assert checked["n"] == 2 and checked["groups"] == 1 and checked["rate"] == 1
    assert checked["low"] == checked["high"] == 1
