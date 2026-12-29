import pytest

from ocr_mech.interventions import classical_local
from ocr_mech.interventions import classical_vote as vote


def test_vote_only_for_small_aligned_changes():
    for second in ("an empty line", "empty", "the filled box", "the empty?", "the eMpty box"):
        assert not vote.disagreements("the empty box", second)
    origin = "the\nempty box"
    edits = vote.disagreements(origin, "the emptty box")
    assert edits == [{"old": "empty", "new": "emptty", "start": 4}]
    assert vote.apply(origin, edits, "swap") == "the\nemptty box"
    assert vote.apply(origin, edits, "confirm") == origin
    edits[0]["fit"] = {"ink": 0.82, "ink_gain": -0.02, "edge_gain": -0.01}
    assert vote.apply(origin, edits, "protect") == origin
    edits[0]["fit"].update(ink_gain=0.02, edge_gain=0.01)
    assert vote.apply(origin, edits, "confirm") == "the\nemptty box"


def test_local_fallback_uses_only_fitted_words_and_original_offsets():
    old = "A sailor climbs the mast."
    pp = "A sailorr climbed the mast."
    assert not vote.disagreements(old, pp)
    edits = classical_local.options(old, pp)
    assert [e["start"] for e in edits] == [2, 9]
    assert classical_local.apply(old, edits) == old
    assert classical_local.apply(old, edits, False) == pp
    edits[1]["fit"] = {"ink": 0.95, "ink_gain": 0.01, "edge_gain": 0.01}
    assert classical_local.apply(old, edits) == "A sailor climbed the mast."
    with pytest.raises(ValueError):
        classical_local.apply(old, edits[::-1], False)
    assert not classical_local.options(old, "unexpected missing words")
    assert not classical_local.options(old, "A sailor climbs the mast?")
