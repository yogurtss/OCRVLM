import pytest

from ocr_mech.metrics import spelling_neighbors as audit


SPAN = dict(prior="data", visible="dcta")
NOTE = [audit.token_id("keep"), audit.token_id("set"), 1]


def test_distinguish_real_cooccurrence_from_an_unrelated_target_elsewhere():
    correct = audit.read_position("data here, keep dcta set.", SPAN, NOTE)
    false = audit.read_position("dcta here, keep data set.", SPAN, NOTE)
    assert correct["stats"]["both"] and false["stats"]["both"]
    assert correct["stats"]["repeated_retained"] and false["stats"]["prior"]
    assert not false["stats"]["target"]
    assert not audit.read_position("keep DCTA set", SPAN, NOTE)["stats"]["target"]
    assert not audit.read_position("keep adcta set", SPAN, NOTE)["stats"]["target"]


def test_both_sides_when_available_and_ambiguity_is_a_miss():
    text = "keep data set. Keep dcta set"
    assert audit.read_position(text, SPAN, NOTE)["position"] == "prior"
    repeated = audit.read_position(text, SPAN, [None, NOTE[1], 1])
    assert repeated["stats"]["ambiguous"] and repeated["stats"]["unresolved"]
    none = audit.read_position("keep dcta set", SPAN, [None, None, None])
    assert none["stats"]["unresolved"] and not none["stats"]["scorable"]
    assert audit.read_position("keep dcta set", SPAN, [NOTE[0], None, None])["stats"]["unknown"]


def test_surrounding_punctuation_is_ignored_but_internal_hyphen_is_retained():
    sample = dict(visible="dcta-set.", prior="data-set.")
    tag = [NOTE[0], audit.token_id("here"), 0]
    assert audit.read_position("keep 34 dcta-set, here", sample, tag)["position"] == "visible"
    assert audit.read_position("keep dcta set here", sample, tag)["position"] == "none"
    assert audit.read_position("keep DATA-set. here", sample, tag)["position"] == "none"
    assert audit.read_position("keep new dcta-set here", sample, tag)["position"] == "none"


def test_count_single_change_and_keep_unknown_targets_in_denominator():
    rows = [dict(sample_id=k, group_id=k[0], spans=[SPAN]) for k in ("a1", "a2", "b3", "c4")]
    a = "data here, keep data set"
    b = "data here, keep dcta set"
    notes = {r["sample_id"]: [NOTE] for r in rows}
    notes["c4"] = [[None, None, 1]]
    texts = {"a1": {"base": a, "read": b}, "a2": {"base": a, "read": b+"!"},
             "b3": {"base": b, "read": a}, "c4": {"base": a, "read": b}}
    stats = audit.evaluate(rows, notes, texts, [("base", "base"), ("base", "read")])
    raw, result = list(audit.adjusted(stats, 1))
    assert raw["p"] == "" and raw["target"] == result["base"] == 1
    assert result["n"] == 4 and result["scorable"] == 3 and result["pages"] == 3
    assert result["prior_to_target"] == 2 and result["single_swap"] == result["target_to_prior"] == 1
    assert result["gain"] == 1 and result["min_without_page"] == -1
    assert result["p_holm"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        list(audit.adjusted(stats, 3))
    with pytest.raises(ValueError, match="crop keys"):
        audit.evaluate(rows, {}, texts, [("base", "read")])


def test_missing_or_invalid_neighbors_do_not_become_hits():
    for tag in [[NOTE[0], "not-a-digest", 0], [None, None, -1], [None, None, True]]:
        with pytest.raises(ValueError):
            audit.neighbors(tag)
    with pytest.raises(ValueError):
        audit.read_position("data", dict(visible="data", prior="data"), NOTE)
    with pytest.raises(ValueError):
        audit.token_id("two words")
    with pytest.raises(ValueError):
        audit.evaluate([dict(sample_id="a", group_id="g", spans=[SPAN])],
                       {"a": []}, {"a": {}}, [("a", "a")])
