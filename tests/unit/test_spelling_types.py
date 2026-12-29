from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_spelling_types as audit


def span(before, after):
    return dict(prior=before, visible=after)


def test_partition_and_direction_are_case_sensitive():
    assert audit.substitution(span("met", "mct")) == ("e_to_c", ("e", "c"), False)
    assert audit.substitution(span("cat", "eat")) == ("other_ceo", ("c", "e"), True)
    assert audit.substitution(span("AREA", "ARCA")) == ("other", ("E", "C"), False)
    assert audit.substitution(span("same", "same")) is None
    with pytest.raises(ValueError):
        audit.substitution(span("both", "boat"))
    with pytest.raises(ValueError):
        audit.substitution(span("words", "word"))


def test_target_in_larger_word_is_not_an_improvement():
    examples = [dict(sample_id="a", group_id="p", spans=[
        span("met", "mct"), span("novel", "nivel"), span("one", "one"),
    ])]
    predictions = dict(a=dict(original="met amct nivel", spaced="mct novel",
                              checked="met mct nivel"))
    stats = {(r["group"], r["method"]): r for r in audit.stratify(examples, predictions)}
    final = stats["all", "checked"]
    assert final["n"] == final["whole"] == 2
    assert final["both"] == final["only"] == 1
    assert final["original_gains"] == final["spaced_gains"] == 1
    assert stats["e_to_c", "original"]["whole"] == 0
    assert stats["other", "spaced"]["original_losses"] == 1
