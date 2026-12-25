from types import SimpleNamespace

from ocr_mech.experiments.cec_table_width import initial_rows, span
from ocr_mech.experiments.cec_width_replay import repair
from ocr_mech.experiments.cec_width_report import variants


def test_width_anchor_uses_prediction_and_requires_full_span():
    assert initial_rows("<fcel>Name<fcel>Field<nl><fcel>A<fcel>B<nl>") is None
    assert initial_rows("<fcel>Title<lcel><nl><fcel>A<nl>") is None
    first = span("<fcel>Title", 3)
    header = "<fcel>A<fcel>B<fcel>C"
    assert initial_rows(first + header + "<nl>") == ("<fcel>Title", 3, header, "<fcel>A")


def test_replay_only_on_conflict_and_reject_incomplete_generation():
    text = "<fcel>Title<lcel><nl><fcel>A<fcel>B<nl>"
    assert repair(None, None, text, 2) == text
    model = SimpleNamespace(encode=list, continue_from=lambda batch, ids, limit: "incomplete")
    assert repair(model, None, text, 3) == text
    model.continue_from = lambda batch, ids, limit: "".join(ids) + "<fcel>A<fcel>B<fcel>C<nl>"
    result = repair(model, None, text, 3)
    assert result == "<fcel>Title<lcel><lcel><nl><fcel>A<fcel>B<fcel>C<nl>"


def test_title_removal_and_body_regeneration_are_separate():
    row = dict(baseline="title<nl>old", cec="a", expanded="b", deferred="title<nl>new",
               omit="new", probe=dict(old_width=4, inferred=4))
    outputs = variants(row)
    assert outputs["width_only"] == row["baseline"]
    assert outputs["drop_only"] == "old"
    assert outputs["omit"] == "new"
