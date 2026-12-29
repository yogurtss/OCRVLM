from pathlib import Path
import sys

import pytest

from ocr_mech.metrics import marked_letter as m

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_marked_letter import merged


NOTE = [m.nearby.token_id("before"), m.nearby.token_id("after"), 0]
SPAN = dict(visible="Rivarside.", prior="Riverside.")


def test_free_position_depends_on_flanks_and_neighbors():
    assert m.locate("before Rivarside after", SPAN, NOTE) == ("visible", 0)
    assert m.locate("before Rivarslde after", SPAN, NOTE) == ("visible", 1)
    assert m.locate("before RivarSide after", SPAN, NOTE) == ("visible", 1)
    assert m.locate("before Rivirslde after", SPAN, NOTE) == ("other", 1)
    assert m.locate("before Riverside after", SPAN, NOTE) == ("prior", 0)
    assert m.locate("before Rivarside elsewhere", SPAN, NOTE) == ("unlocated", None)
    assert m.locate("before Rivarside after", SPAN, [None, None, 0]) == ("unmarked", None)


def test_repeated_positions_and_deletion_cannot_credit_a_hit():
    text = "before Rivarside after before Riverside after"
    assert m.locate(text, SPAN, NOTE) == ("ambiguous", None)
    assert m.locate("before Rivrside after", SPAN, NOTE)[0] in ("ambiguous", "deleted")
    assert m.locate("before Rivarside after", dict(prior="river", visible="rivar"), NOTE)[0] == "unlocated"
    with pytest.raises(ValueError):
        m.pattern(dict(prior="a-b", visible="acb"))


def test_deletion_tie_at_multiple_repeated_letters():
    v = list(m.align("abc", "de", "abcde"))
    assert min(s for s, i in v) == 1 and (1, None) in v
    assert sum(s == 1 for s, i in v) == 3
    assert m.prefix_costs("ab", "abc") == [2, 1, 0, 1]


def test_different_source_page_and_denominators():
    examples = [dict(sample_id=str(i), spans=[SPAN, dict(prior="abc", visible="abc")],
                     group_id=i//2) for i in range(3)]
    notes = {r["sample_id"]: [NOTE, NOTE] for r in examples}
    pred = {"0": dict(m="before Rivarslde after"), "1": dict(m="before Riverside after"),
            "2": dict(m="missing")}
    total, = m.summarize(examples, notes, pred, ["m"])
    assert total["n"] == total["same"] == 3 and total["visible_one"] == total["prior"] == 1
    assert total["control_visible"] == 1 and total["control_prior"] == 0
    with pytest.raises(ValueError):
        list(m.summarize(examples[:2], {k: notes[k] for k in ("0", "1")},
                         {k: pred[k] for k in ("0", "1")}, ["m"]))


def test_reject_alternative_readers_with_other_starting_transcripts():
    record = dict(source="A", before="B", results=dict(templates=dict(pred="C")))
    old = {"k": dict(original="A", checked="A")}
    result = merged(old, {"k": dict(original=record, checked=record)})
    assert result["k"]["shape_single"] == "B" and result["k"]["templates_checked"] == "C"
    assert old["k"] == dict(original="A", checked="A")
    with pytest.raises(ValueError):
        merged(old, {"k": dict(original=record, checked=dict(record, source="D"))})
