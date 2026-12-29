from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import probe_spaced_blocks as panels


RAW = "I felt last and rode."
FIRST = "I felt lost and rode."
BOTH = "I felt lost and rose."


def old():
    picks = dict(
        baseline=RAW, review=BOTH, printed_agreement=BOTH, spelling_gap=FIRST,
        local_first=FIRST, block_check="Different surface", block_major=FIRST, printed_first=BOTH,
    )
    parent = dict(route="grid", movable=True, choices=picks)
    printed = dict(pred=BOTH, edits=[
        dict(start=7, end=11, old="last", new="lost", box=(1, 1, 60, 18)),
        dict(start=16, end=20, old="rode", new="rose", box=(3, 23, 62, 40)),
    ])
    first = dict(records=[dict(reads=dict(gap=t)) for t in ("lost", "rode")],
                 variants=dict(gap=dict(pred=FIRST, rejected_budget=0)))
    ctx = SimpleNamespace(encode=list, tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)))
    return ctx, parent, printed, first


def read(text, cap=False):
    return dict(pred=text, truncated=cap)


def test_only_unresolved_local_edits_can_be_added_and_reencoding_is_required():
    ctx, parent, printed, first = old()
    extras = {"1": dict(spaced=read("ro se"), padded=read("rose", True), frame=read("Rose"))}
    result = panels.decide(ctx, parent, printed, first, extras, 512, panels.VIEWS)
    assert result["counts"]["extra_reads"] == 1 and result["counts"]["spaced_added"] == 1
    item = panels.combine(parent, result)
    assert item["texts"]["spaced_check"] == item["texts"]["spaced_major"] == BOTH
    assert item["texts"]["padded_check"] == item["texts"]["frame_check"] == FIRST
    assert panels.required(parent, item, "archive")
    for limit in [len(BOTH), 512]:
        if limit == 512:
            ctx.tok.decode = lambda ids, **kwargs: "corruption"
        refused = panels.decide(ctx, parent, printed, first, extras, limit, panels.VIEWS)
        assert refused["counts"]["spaced_rejected"] == 1
        assert panels.combine(parent, refused)["texts"]["spaced_check"] == FIRST


def test_skip_early_stops_and_unchallenged_or_fully_accepted_spelling():
    _, record, _, _ = old()
    assert panels.eligible(record)
    for route in ("rows", "parts", "edge", "grid"):
        locked = dict(record, route=route, movable=False)
        assert not panels.eligible(locked)
        assert panels.combine(locked, None)["counts"]["extra_reads"] == 0
        with pytest.raises(ValueError, match="gate"):
            panels.combine(locked, {})
    record["choices"]["printed_agreement"] = FIRST
    assert not panels.eligible(record)
    item = panels.combine(record, None)
    assert item["texts"]["spaced_check"] == FIRST
    assert panels.required(record, item, "mini") and not panels.required(record, item, "archive")


def test_image_mode_reads_only_the_second_word_once(monkeypatch):
    ctx, record, printed, first = old()
    im = Image.new("RGB", (70, 42), "white")
    calls = []

    def capture(net, view):
        calls.append(view.size)
        return read("r o s e"), None

    monkeypatch.setattr(panels.scale, "capture", capture)
    result = panels.observe(ctx, im, record, printed, first, 512, controls=False)
    assert calls == [(73, 17)]
    assert panels.combine(record, result, controls=False)["texts"]["spaced_check"] == BOTH
    with pytest.raises(ValueError, match="additional views"):
        panels.decide(ctx, record, printed, first, {}, 512, panels.VIEWS)
    with pytest.raises(ValueError, match="First pass"):
        panels.decide(ctx, record, printed, dict(first, variants={"gap": {"pred": "other"}}),
                      {}, 512, panels.VIEWS)


def test_word_entry_keeps_original_when_both_views_disagree(monkeypatch):
    image = Image.new("RGB", (48, 12), "white")
    calls = []
    outputs = iter([read("last"), read("l ost"), read("last"), read("last"), read("last")])

    def greedy(batch, limit):
        calls.append(limit)
        yield next(outputs)

    monkeypatch.setattr(panels.word_literal, "read_gap", lambda ctx, im: read("last"))
    ctx = SimpleNamespace(prepare=lambda imgs, task: imgs[0], greedy=greedy)
    aux = SimpleNamespace(read=lambda im: ("lost", 0))
    assert panels.transcribe_word(ctx, aux, image) == dict(pred="lost", extra_reads=1)
    assert panels.transcribe_word(ctx, aux, image) == dict(pred="last", extra_reads=1)
    aux.read = lambda im: ("last", 0)
    assert panels.transcribe_word(ctx, aux, image) == dict(pred="last", extra_reads=0)
    assert calls == [48] * 5


def test_audit_cannot_ignore_a_changed_live_prediction_or_omit_refusals():
    _, record, _, _ = old()
    locked = dict(record, route="rows", movable=False)
    item = panels.combine(locked, None)
    panels.compare_live(item, item)
    with pytest.raises(ValueError, match="disagrees"):
        panels.compare_live(dict(item, texts=dict(item["texts"], spaced_check="drift")), item)
    rows = [dict(source="synth_ctrl", sample_id=str(i), task="text", group_id="g", gt=BOTH)
            for i in range(2)]
    with pytest.raises(ValueError, match="missing"):
        list(panels.summarize(rows, {"0": item}, None))
    scores = list(panels.summarize(rows, {"0": item, "1": item}, None))
    effect, = (t for t in scores if (t["reference"], t["method"]) == ("local_first", "spaced_check"))
    assert effect["n"] == 2 and effect["extra_reads"] == effect["changed"] == 0
