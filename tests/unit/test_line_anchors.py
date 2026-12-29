import pytest

from ocr_mech.metrics.line_anchors import aggregate, descriptions, replacements, source


def test_two_anchors_require_known_spacing_and_unique_occurrences():
    assert replacements("甲乙丙丁戊", "上甲乙未丁戊", "甲乙丙丁戊下", 2) == (1, 0)
    assert replacements("甲乙丙丁戊", "甲乙丙丁戊", "甲乙丁丁戊", 2) == (0, 1)
    assert replacements("甲乙丙丁戊", "甲乙丁戊", "甲乙丙丁戊", 2) == (0, 0)
    assert replacements("甲甲丙丁戊", "甲甲甲未丁戊", "甲甲丙丁戊", 2) == (0, 0)
    assert replacements("甲甲丙丁戊", "甲甲未丁戊", "甲甲丙丁戊丁戊", 2) == (0, 0)
    with pytest.raises(ValueError):
        replacements("a", "b", "a", 0)


def test_distinguishes_source_when_both_neighbors_share_fragments():
    assert source("1234", [], "1234") == "unregistered"
    assert source("1234", ["12345", "ABCDEF"], "ABCDEF") == "ambiguous"
    assert source("12345", ["1234", "ABCDEF"], "1234") == "neither"
    assert source("12345", ["1234", "ABCDEF"], "12345ABCDEF") == "both"
    assert source("12345", ["1234", "ABCDEF"], "1234ABCDE") == "donor"


def test_count_each_line_once_and_preserve_zero_support():
    good = descriptions("12345", ["67890"], "67890", "12345", 2)
    punctuation = descriptions("123,45", ["67890"], "123，45", "123,45", 2)
    literal = descriptions("12345", [], "6789012345", "12345", 2)
    all_rows, strict = aggregate([good, punctuation, literal])
    assert all_rows["rows"] == 3 and strict["rows"] == 2
    assert strict["donor_to_target"] == strict["body_beyond"] == 1
    assert strict["new_exact"] == 2 and strict["anchored_repaired"] == 0
    assert list(aggregate([literal]))[1]["before_target"] == 0
    with pytest.raises(ValueError):
        list(aggregate([]))
